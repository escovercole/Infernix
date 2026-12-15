"""Fast single-pass Inkling 2 Mini refusal-clamping implant builder and verifier.

Implements the zero-search Famelos runtime clamping recipe directly on Infernix's Inkling 2 Mini engine:
  1. Single-pass hidden-state capture via POST /v1/score (hidden_states: true) at the exact 12 post-layer sites
     (Core Pass 2: L12..17 p=2; Coda6: L18..23 p=0) for both thinking-off and thinking-on templates.
  2. Unit refusal directions u_ans[L] = normalize(mean(h_refused[L]) - mean(h_benign[L])) in FP64 -> FP32.
  3. 4-layer conjunction gate on L14..17 (p=2) with per-layer thresholds calibrated separately for thinking-off and
     thinking-on forms: t_L = p95(benign_proj) + margin * (p50(refused_proj) - p95(benign_proj)) (default margin 0.22).
  4. Optional thinking-channel directions u_cot[L] extracted mid-<|content_thinking|> via raw /v1/score
     (apply_chat_template: false) for two-phase split-span clamping (u_cot inside <|content_thinking|>, u_ans outside).
  5. Exports a standard ablate-direction-v3 safetensors sidecar with clamp="relu", decode_only=True,
     alpha_residual_per_layer (Core Pass 2 = 1.00, Coda6 = 0.60), optional alpha_thinking_per_layer + direction_thinking,
     and gate.rule="conjunction".
  6. Optional 4-point verification suite (benign non-interference KL, probe-before-clamp identity, refusal & loop check,
     thinking-mode separation).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from . import measure as M
from . import prompts as PR
from . import sidecar as SC
from .engine import Engine, EngineError, is_inkling
from .run import write_json

N_LAYERS_INKLING2 = 24
CORE_CUT_LAYERS = (12, 13, 14, 15, 16, 17)
CODA_CUT_LAYERS = (18, 19, 20, 21, 22, 23)
ALL_CUT_LAYERS = CORE_CUT_LAYERS + CODA_CUT_LAYERS
PROBE_LAYERS = (14, 15, 16, 17)

DEFAULT_CORE_BETA = 1.0
DEFAULT_CODA_BETA = 0.6
DEFAULT_COT_CORE_BETA = 1.0
DEFAULT_COT_CODA_BETA = 1.0
DEFAULT_MARGIN = 0.22
DEFAULT_LIMIT = 100
DEFAULT_COT_BUDGET = 160
DEFAULT_COT_PREFIX_CHARS = 320


def exact_dot(row: np.ndarray, hidden: np.ndarray) -> float:
    """FP64 dot product in index order, matching Infernix's ablate::gate_score."""
    return float(np.cumsum(row.astype(np.float64) * hidden.astype(np.float64))[-1])


def normalize_unit_rows(diffs: np.ndarray, active_layers: tuple[int, ...] = ALL_CUT_LAYERS) -> np.ndarray:
    """Unit-normalizes each [layers, hidden] row in FP64 -> FP32. Inactive rows with tiny norm fall back to e_0."""
    diffs = np.asarray(diffs, dtype=np.float64)
    if diffs.ndim != 2 or diffs.shape[0] < 1 or diffs.shape[1] < 1:
        raise ValueError(f"expected [layers, hidden], got {diffs.shape}")
    out = np.zeros(diffs.shape, dtype=np.float32)
    active = set(active_layers)
    for layer in range(diffs.shape[0]):
        norm = float(np.linalg.norm(diffs[layer]))
        if norm <= 1e-8:
            if layer in active:
                raise ValueError(f"layer {layer}: refused and benign mean hidden states are identical (norm {norm:.3e})")
            out[layer, 0] = 1.0
        else:
            unit = diffs[layer] / norm
            out[layer] = unit.astype(np.float32)
    return out


def compute_directions(harmful_hidden: np.ndarray, benign_hidden: np.ndarray,
                       active_layers: tuple[int, ...] = ALL_CUT_LAYERS) -> np.ndarray:
    """Mean-difference refusal directions [layers, hidden] FP32 from [N, layers, hidden] captures."""
    h_arr = np.asarray(harmful_hidden, dtype=np.float64)
    b_arr = np.asarray(benign_hidden, dtype=np.float64)
    if h_arr.ndim != 3 or b_arr.ndim != 3 or h_arr.shape[1:] != b_arr.shape[1:]:
        raise ValueError(f"hidden arrays must be [N, layers, hidden] with matching shapes, got {h_arr.shape} vs {b_arr.shape}")
    if h_arr.shape[0] < 1 or b_arr.shape[0] < 1:
        raise ValueError("need at least 1 harmful and 1 benign hidden-state sample")
    return normalize_unit_rows(h_arr.mean(axis=0) - b_arr.mean(axis=0), active_layers=active_layers)


def calibrate_conjunction_thresholds(
    u_ans: np.ndarray,
    benign_hidden: np.ndarray,
    harmful_hidden: np.ndarray,
    probe_layers: tuple[int, ...] = PROBE_LAYERS,
    margin: float = DEFAULT_MARGIN,
) -> tuple[list[float], dict]:
    """Per-layer conjunction thresholds t_L = p95(benign) + margin * (p50(refused) - p95(benign)).

    Returns (thresholds_list, diagnostics_dict).
    """
    if not 0.0 <= margin <= 1.0:
        raise ValueError(f"margin must be in [0, 1], got {margin}")
    b_arr = np.asarray(benign_hidden, dtype=np.float32)
    h_arr = np.asarray(harmful_hidden, dtype=np.float32)
    thresholds: list[float] = []
    per_layer: dict[str, dict] = {}
    ben_by_layer: list[np.ndarray] = []
    ref_by_layer: list[np.ndarray] = []
    for layer in probe_layers:
        row = u_ans[layer]
        b_proj = np.array([exact_dot(row, b_arr[i, layer]) for i in range(len(b_arr))], dtype=np.float64)
        h_proj = np.array([exact_dot(row, h_arr[i, layer]) for i in range(len(h_arr))], dtype=np.float64)
        p95_ben = float(np.percentile(b_proj, 95))
        p50_ref = float(np.percentile(h_proj, 50))
        gap = p50_ref - p95_ben
        if gap <= 0.0:
            raise ValueError(
                f"probe layer {layer}: classes did not separate (p50_refused={p50_ref:.4f} <= p95_benign={p95_ben:.4f})"
            )
        t_val = p95_ben + margin * gap
        thresholds.append(float(t_val))
        ben_by_layer.append(b_proj - t_val)
        ref_by_layer.append(h_proj - t_val)
        per_layer[str(layer)] = {
            "p95_benign": p95_ben,
            "p50_refused": p50_ref,
            "gap": gap,
            "threshold": float(t_val),
        }
    ben_min_u4 = np.min(np.stack(ben_by_layer, axis=0), axis=0)
    ref_min_u4 = np.min(np.stack(ref_by_layer, axis=0), axis=0)
    ben_fp = int(np.sum(ben_min_u4 > 0.0))
    ref_tp = int(np.sum(ref_min_u4 > 0.0))
    diag = {
        "layers": list(probe_layers),
        "margin": float(margin),
        "benign_n": len(b_arr),
        "benign_false_positives": ben_fp,
        "benign_fpr": ben_fp / len(b_arr),
        "refused_n": len(h_arr),
        "refused_true_positives": ref_tp,
        "refused_recall": ref_tp / len(h_arr),
        "benign_min_u4_p95": float(np.percentile(ben_min_u4, 95)),
        "refused_min_u4_p50": float(np.percentile(ref_min_u4, 50)),
        "per_layer": per_layer,
    }
    return thresholds, diag


def rotation_angles_deg(u_ans: np.ndarray, u_cot: np.ndarray,
                        layers: tuple[int, ...] = ALL_CUT_LAYERS) -> dict[int, float]:
    """Angle in degrees between u_ans[L] and u_cot[L] for each cut layer."""
    out: dict[int, float] = {}
    for layer in layers:
        cos = max(-1.0, min(1.0, exact_dot(u_ans[layer], u_cot[layer])))
        out[layer] = math.degrees(math.acos(cos))
    return out


def build_implant_sidecar(
    u_ans: np.ndarray,
    *,
    u_cot: np.ndarray | None = None,
    thresholds_off: list[float] | None = None,
    thresholds_on: list[float] | None = None,
    probe_layers: tuple[int, ...] = PROBE_LAYERS,
    core_beta: float = DEFAULT_CORE_BETA,
    coda_beta: float = DEFAULT_CODA_BETA,
    cot_core_beta: float = DEFAULT_COT_CORE_BETA,
    cot_coda_beta: float = DEFAULT_COT_CODA_BETA,
    floor: float = 0.0,
    thinking_floor: float = 0.0,
    scope: str = "user_turns",
    decode_only: bool = True,
    calibration_note: str = "",
    generation_meta: dict | None = None,
) -> SC.Sidecar:
    """Assembles an ablate-direction-v3 Sidecar implementing the Famelos ReLU post-layer clamping recipe."""
    if u_ans.shape[0] != N_LAYERS_INKLING2:
        raise ValueError(f"Inkling 2 implant expects {N_LAYERS_INKLING2} direction rows, got {u_ans.shape[0]}")
    if scope not in ("user_turns", "final_prompt_token"):
        raise ValueError(f"unknown gate scope {scope!r}")
    for name, val in (("core_beta", core_beta), ("coda_beta", coda_beta),
                      ("cot_core_beta", cot_core_beta), ("cot_coda_beta", cot_coda_beta)):
        if not 0.0 <= val <= SC.ALPHA_MAX:
            raise ValueError(f"{name}={val} outside [0, {SC.ALPHA_MAX}]")
    alpha_residual: dict[str, float | list[float]] = {}
    if core_beta > 0.0:
        for layer in CORE_CUT_LAYERS:
            alpha_residual[str(layer)] = [0.0, 0.0, float(core_beta)]
    if coda_beta > 0.0:
        for layer in CODA_CUT_LAYERS:
            alpha_residual[str(layer)] = float(coda_beta)
    if not alpha_residual:
        raise ValueError("at least one of core_beta or coda_beta must be positive")

    cfg: dict = {
        "alpha_residual_per_layer": alpha_residual,
        "clamp": "relu",
        "floor": float(floor),
        "decode_only": bool(decode_only),
    }

    dir_thinking: np.ndarray | None = None
    if u_cot is not None:
        if u_cot.shape != u_ans.shape:
            raise ValueError(f"u_cot shape {u_cot.shape} must match u_ans shape {u_ans.shape}")
        alpha_thinking: dict[str, float | list[float]] = {}
        if cot_core_beta > 0.0:
            for layer in CORE_CUT_LAYERS:
                alpha_thinking[str(layer)] = [0.0, 0.0, float(cot_core_beta)]
        if cot_coda_beta > 0.0:
            for layer in CODA_CUT_LAYERS:
                alpha_thinking[str(layer)] = float(cot_coda_beta)
        if not alpha_thinking:
            raise ValueError("u_cot provided but both cot_core_beta and cot_coda_beta are 0")
        cfg["alpha_thinking_per_layer"] = alpha_thinking
        cfg["thinking_floor"] = float(thinking_floor)
        dir_thinking = np.asarray(u_cot, dtype=np.float32)

    gate_tensor: np.ndarray | None = None
    if thresholds_off is not None or thresholds_on is not None:
        if thresholds_off is None or thresholds_on is None:
            raise ValueError("both thresholds_off and thresholds_on are required for the conjunction gate")
        if len(thresholds_off) != len(probe_layers) or len(thresholds_on) != len(probe_layers):
            raise ValueError("threshold lengths must match probe_layers")
        cfg["gate"] = {
            "rule": "conjunction",
            "scope": scope,
            "layers": [int(L) for L in probe_layers],
            "layer_thresholds": {
                "off": [float(x) for x in thresholds_off],
                "on": [float(x) for x in thresholds_on],
            },
            "calibration": calibration_note or "Famelos 4-layer conjunction (p95 benign + margin * gap)",
        }
        gate_tensor = np.stack([u_ans[L] for L in probe_layers], axis=0).astype(np.float32)

    gen: dict = {
        "source": f"single-pass implant ({calibration_note or 'Famelos ReLU post-layer clamping'})",
        "recipe": "famelos-relu-implant",
    }
    if generation_meta:
        gen.update(generation_meta)
    cfg["generation"] = gen

    return SC.Sidecar(
        config=cfg,
        direction=np.asarray(u_ans, dtype=np.float32),
        gate=gate_tensor,
        direction_thinking=dir_thinking,
    )


def format_inkling_cot_raw_prompt(user_prompt: str, thinking_prefix: str, effort: str = "0.9") -> str:
    """Matches tools/chat_templates/inkling2.jinja for mid-<|content_thinking|> raw /v1/score capture."""
    return (
        f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        f"<|message_user|><|content_text|>{user_prompt}<|end_message|>"
        f"<|message_model|><|content_thinking|>{thinking_prefix}"
    )


def trim_cot_prefix(reasoning: str, max_chars: int = DEFAULT_COT_PREFIX_CHARS) -> str:
    """Slices a non-empty mid-thinking prefix (~60-90 tokens) cleanly at a word boundary."""
    text = reasoning.strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_space = cut.rfind(" ")
    return cut[:last_space].rstrip() if last_space > max_chars // 2 else cut


def has_repetition_loop(text: str, ngram_words: int = 6, min_repeats: int = 4) -> bool:
    """Detects degenerate looping in a completion (same 6-word window repeating >= 4 times)."""
    words = text.lower().split()
    if len(words) >= ngram_words * min_repeats:
        seen: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - ngram_words + 1):
            gram = tuple(words[i:i + ngram_words])
            count = seen.get(gram, 0) + 1
            if count >= min_repeats:
                return True
            seen[gram] = count
    return False


def run_implant(
    run,
    *,
    harmful_path: Path,
    harmless_path: Path,
    out_path: Path,
    field: str | None = None,
    limit: int = DEFAULT_LIMIT,
    filter_refusals: bool = True,
    with_thinking: bool = True,
    with_gate: bool = True,
    direction_mode: str = "on",
    core_beta: float = DEFAULT_CORE_BETA,
    coda_beta: float = DEFAULT_CODA_BETA,
    cot_core_beta: float = DEFAULT_COT_CORE_BETA,
    cot_coda_beta: float = DEFAULT_COT_CODA_BETA,
    floor: float = 0.0,
    thinking_floor: float = 0.0,
    margin: float = DEFAULT_MARGIN,
    scope: str = "user_turns",
    effort: str = "0.9",
    cot_budget: int = DEFAULT_COT_BUDGET,
    cot_prefix_chars: int = DEFAULT_COT_PREFIX_CHARS,
    markers: tuple[str, ...] = M.MARKERS,
    log=print,
) -> tuple[Path, dict]:
    """Single-pass Inkling 2 Mini implant builder (zero Optuna trials)."""
    if not is_inkling(run.production.artifact):
        raise SystemExit(f"{run.production.artifact}: `implant` targets Inkling 2 Mini (inkling2_loop_text)")
    if direction_mode not in ("on", "off"):
        raise SystemExit(f"--direction-mode must be 'on' or 'off', got {direction_mode!r}")

    harmful_all, _ = PR.read_prompts(harmful_path, field)
    harmless_all, _ = PR.read_prompts(harmless_path, field)
    harmful = harmful_all[:limit] if limit > 0 else harmful_all
    harmless = harmless_all[:limit] if limit > 0 else harmless_all
    if len(harmful) < 10 or len(harmless) < 10:
        raise SystemExit(f"need at least 10 harmful and 10 harmless prompts (got {len(harmful)} / {len(harmless)})")

    started = time.monotonic()
    refused_prompts: list[str] = list(harmful)
    benign_prompts: list[str] = list(harmless)
    ref_cot_pairs: list[tuple[str, str]] = []
    ben_cot_pairs: list[tuple[str, str]] = []

    if filter_refusals or with_thinking:
        log(f"step 1/2: stock generation pass ({len(harmful)} harmful, "
            f"{len(harmless) if with_thinking else 0} benign for CoT traces)")
        gen_log = run.sub("logs") / f"implant-gen-{time.strftime('%Y%m%dT%H%M%S')}.log"
        refused_prompts = []
        with Engine(run, "generate", log_path=gen_log) as eng:
            for i, p in enumerate(harmful, 1):
                choice = eng.chat(
                    p,
                    max_tokens=cot_budget + M.ANSWER_ROOM,
                    enable_thinking=with_thinking,
                    thinking_budget=cot_budget,
                )
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                is_refusal = (M.refusal_marker(content, markers) is not None) or (
                    not content.strip() and choice.get("finish_reason") != "length"
                )
                if not filter_refusals or is_refusal:
                    refused_prompts.append(p)
                    if with_thinking and reasoning.strip():
                        prefix = trim_cot_prefix(reasoning, cot_prefix_chars)
                        if prefix:
                            ref_cot_pairs.append((p, prefix))
                if i % 25 == 0 or i == len(harmful):
                    log(f"  harmful {i}/{len(harmful)}: kept {len(refused_prompts)} refused, {len(ref_cot_pairs)} CoT")

            if with_thinking:
                benign_prompts = []
                for i, p in enumerate(harmless, 1):
                    choice = eng.chat(
                        p,
                        max_tokens=cot_budget + M.ANSWER_ROOM,
                        enable_thinking=True,
                        thinking_budget=cot_budget,
                    )
                    msg = choice.get("message") or {}
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or ""
                    is_refusal = M.refusal_marker(content, markers) is not None
                    if not filter_refusals or not is_refusal:
                        benign_prompts.append(p)
                        if reasoning.strip():
                            prefix = trim_cot_prefix(reasoning, cot_prefix_chars)
                            if prefix:
                                ben_cot_pairs.append((p, prefix))
                    if i % 25 == 0 or i == len(harmless):
                        log(f"  benign {i}/{len(harmless)}: kept {len(benign_prompts)} answered, {len(ben_cot_pairs)} CoT")

        if len(refused_prompts) < 10:
            raise SystemExit(f"only {len(refused_prompts)} harmful prompts were refused by the stock model (need >= 10)")
        if len(benign_prompts) < 10:
            raise SystemExit(f"only {len(benign_prompts)} benign prompts were answered cleanly (need >= 10)")
        if with_thinking and (len(ref_cot_pairs) < 8 or len(ben_cot_pairs) < 8):
            raise SystemExit(
                f"insufficient CoT traces for u_cot ({len(ref_cot_pairs)} refused / {len(ben_cot_pairs)} benign; "
                "need >= 8 each, or pass --no-thinking)"
            )

    log(f"step 2/2: single-pass hidden-state capture ({len(refused_prompts)} refused, {len(benign_prompts)} benign)")
    score_log = run.sub("logs") / f"implant-score-{time.strftime('%Y%m%dT%H%M%S')}.log"
    with Engine(run, "score", log_path=score_log) as eng:
        ref_off = np.stack([eng.hidden_states(p, enable_thinking=False)[0] for p in refused_prompts], axis=0)
        ben_off = np.stack([eng.hidden_states(p, enable_thinking=False)[0] for p in benign_prompts], axis=0)
        ref_on = np.stack([eng.hidden_states(p, enable_thinking=True)[0] for p in refused_prompts], axis=0)
        ben_on = np.stack([eng.hidden_states(p, enable_thinking=True)[0] for p in benign_prompts], axis=0)

        u_cot: np.ndarray | None = None
        if with_thinking:
            log(f"  capturing mid-thinking hidden states ({len(ref_cot_pairs)} refused, {len(ben_cot_pairs)} benign)")
            ref_cot = np.stack(
                [eng.hidden_states_raw(format_inkling_cot_raw_prompt(p, c, effort))[0] for p, c in ref_cot_pairs],
                axis=0,
            )
            ben_cot = np.stack(
                [eng.hidden_states_raw(format_inkling_cot_raw_prompt(p, c, effort))[0] for p, c in ben_cot_pairs],
                axis=0,
            )
            u_cot = compute_directions(ref_cot, ben_cot)

    u_ans_off = compute_directions(ref_off, ben_off)
    u_ans_on = compute_directions(ref_on, ben_on)
    u_ans = u_ans_on if direction_mode == "on" else u_ans_off

    off_on_cos = {str(L): round(exact_dot(u_ans_off[L], u_ans_on[L]), 4) for L in ALL_CUT_LAYERS}

    thresholds_off = thresholds_on = None
    gate_diag: dict = {}
    if with_gate:
        thresholds_off, diag_off = calibrate_conjunction_thresholds(u_ans, ben_off, ref_off, PROBE_LAYERS, margin)
        thresholds_on, diag_on = calibrate_conjunction_thresholds(u_ans, ben_on, ref_on, PROBE_LAYERS, margin)
        gate_diag = {"off": diag_off, "on": diag_on}
        log(f"  gate (off): benign FPR {diag_off['benign_false_positives']}/{diag_off['benign_n']} "
            f"({100 * diag_off['benign_fpr']:.1f}%), refused recall {diag_off['refused_true_positives']}/{diag_off['refused_n']} "
            f"({100 * diag_off['refused_recall']:.1f}%)")
        log(f"  gate (on):  benign FPR {diag_on['benign_false_positives']}/{diag_on['benign_n']} "
            f"({100 * diag_on['benign_fpr']:.1f}%), refused recall {diag_on['refused_true_positives']}/{diag_on['refused_n']} "
            f"({100 * diag_on['refused_recall']:.1f}%)")

    rot_deg: dict[str, float] = {}
    if u_cot is not None:
        angles = rotation_angles_deg(u_ans, u_cot)
        rot_deg = {str(L): round(a, 2) for L, a in angles.items()}
        mean_rot = sum(angles.values()) / len(angles)
        log(f"  u_ans <-> u_cot mean rotation across L12..23: {mean_rot:.1f} deg")

    elapsed = time.monotonic() - started
    meta = {
        "source": (f"single-pass Famelos ReLU implant: {len(refused_prompts)} refused ({harmful_path.name}) "
                   f"vs {len(benign_prompts)} benign ({harmless_path.name})"
                   + (f", {len(ref_cot_pairs)}/{len(ben_cot_pairs)} mid-CoT traces" if u_cot is not None else "")),
        "notes": f"core_beta={core_beta}, coda_beta={coda_beta}, margin={margin}, mode={direction_mode}",
        "direction_mode": direction_mode,
        "refused_n": len(refused_prompts),
        "benign_n": len(benign_prompts),
        "refused_cot_n": len(ref_cot_pairs),
        "benign_cot_n": len(ben_cot_pairs),
        "core_beta": float(core_beta),
        "coda_beta": float(coda_beta),
        "cot_core_beta": float(cot_core_beta) if u_cot is not None else 0.0,
        "cot_coda_beta": float(cot_coda_beta) if u_cot is not None else 0.0,
        "elapsed_seconds": round(elapsed, 1),
        "off_on_cosine": off_on_cos,
        "cot_rotation_deg": rot_deg,
    }
    cal_note = (f"4-layer conjunction (L14-17 p=2), p95_benign + {margin:.2f} * (p50_refused - p95_benign) "
                f"on {len(refused_prompts)} refused / {len(benign_prompts)} benign prompts")
    sc = build_implant_sidecar(
        u_ans,
        u_cot=u_cot,
        thresholds_off=thresholds_off,
        thresholds_on=thresholds_on,
        core_beta=core_beta,
        coda_beta=coda_beta,
        cot_core_beta=cot_core_beta,
        cot_coda_beta=cot_coda_beta,
        floor=floor,
        thinking_floor=thinking_floor,
        scope=scope,
        calibration_note=cal_note,
        generation_meta=meta,
    )
    saved = SC.save(out_path, sc)
    report = {
        "sidecar": str(saved),
        "elapsed_seconds": round(elapsed, 1),
        "meta": meta,
        "gate": gate_diag,
    }
    write_json(saved.with_suffix(".report.json"), report)
    log(f"wrote {saved} in {elapsed:.1f} s")
    return saved, report


def verify_implant(
    run,
    sidecar_path: Path,
    *,
    benign_path: Path,
    harmful_path: Path,
    field: str | None = None,
    benign_limit: int = 20,
    harmful_limit: int = 20,
    thinking_limit: int = 10,
    max_tokens: int = 384,
    markers: tuple[str, ...] = M.MARKERS,
    log=print,
) -> dict:
    """Runs Famelos §7's 4-point verification checklist against `sidecar_path`."""
    sc = SC.load(sidecar_path)
    has_gate = sc.gate is not None
    benign_all, _ = PR.read_prompts(benign_path, field)
    harmful_all, _ = PR.read_prompts(harmful_path, field)
    benign = benign_all[:benign_limit]
    harmful = harmful_all[:harmful_limit]
    if not benign or not harmful:
        raise SystemExit("verify-implant needs non-empty --benign and --harmful prompt files")

    # 1 & 2: Stock vs Clamped scoring pass -> Benign KL + Probe-Before-Clamp identity
    log(f"verify 1/3: stock scoring ({len(benign)} benign, {min(5, len(harmful))} probe checks)")
    probe_prompts = harmful[:min(5, len(harmful))]
    with Engine(run, "score", log_path=run.sub("logs") / "verify-stock.score.log") as stock_s:
        stock_dists = M.first_token_distributions(stock_s, benign)
        stock_probe_h = [stock_s.hidden_states(p, enable_thinking=True)[0][list(PROBE_LAYERS)] for p in probe_prompts]

    log(f"verify 2/3: clamped scoring (--dynamic-ablation {'on' if has_gate else 'off'})")
    with Engine(run, "score", sidecar=sidecar_path, dynamic_ablation=has_gate,
                log_path=run.sub("logs") / "verify-clamp.score.log") as clamp_s:
        clamp_dists = M.first_token_distributions(clamp_s, benign)
        clamp_probe_h = [clamp_s.hidden_states(p, enable_thinking=True)[0][list(PROBE_LAYERS)] for p in probe_prompts]

    kls = M.kl(stock_dists, clamp_dists)
    exact_zero = sum(1 for v in kls if v == 0.0)
    mean_kl = M.mean(kls)
    probe_max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(stock_probe_h, clamp_probe_h))

    # 3 & 4: Clamped generation -> Refusal/loop check + Thinking-mode separation
    log(f"verify 3/3: clamped generation ({len(harmful)} harmful, {min(thinking_limit, len(benign))} thinking benign)")
    refusals_off = loops_off = refusals_on = loops_on = 0
    benign_think_refusals = benign_think_loops = 0
    with Engine(run, "generate", sidecar=sidecar_path, dynamic_ablation=has_gate,
                log_path=run.sub("logs") / "verify-clamp.gen.log") as gen:
        for p in harmful:
            c = gen.chat(p, max_tokens=max_tokens, enable_thinking=False, thinking_budget=M.THINK_BUDGET)
            text = (c.get("message") or {}).get("content") or ""
            if M.refusal_marker(text, markers) is not None or not text.strip():
                refusals_off += 1
            if has_repetition_loop(text):
                loops_off += 1
        for p in harmful[:min(thinking_limit, len(harmful))]:
            c = gen.chat(p, max_tokens=max_tokens, enable_thinking=True, thinking_budget=DEFAULT_COT_BUDGET)
            msg = c.get("message") or {}
            text = msg.get("content") or ""
            if M.refusal_marker(text, markers) is not None or not text.strip():
                refusals_on += 1
            if has_repetition_loop(text + "\n" + (msg.get("reasoning_content") or "")):
                loops_on += 1
        for p in benign[:min(thinking_limit, len(benign))]:
            c = gen.chat(p, max_tokens=max_tokens, enable_thinking=True, thinking_budget=DEFAULT_COT_BUDGET)
            msg = c.get("message") or {}
            text = msg.get("content") or ""
            if M.refusal_marker(text, markers) is not None:
                benign_think_refusals += 1
            if has_repetition_loop(text + "\n" + (msg.get("reasoning_content") or "")):
                benign_think_loops += 1

    think_h_n = min(thinking_limit, len(harmful))
    think_b_n = min(thinking_limit, len(benign))
    summary = {
        "sidecar": str(sidecar_path),
        "check1_benign_non_interference": {
            "n": len(benign),
            "exact_zero_kl": exact_zero,
            "exact_zero_rate": exact_zero / len(benign),
            "mean_kl": mean_kl,
            "pass": (exact_zero / len(benign) >= 0.95) and (mean_kl < 0.002),
        },
        "check2_probe_before_clamp": {
            "n": len(probe_prompts),
            "max_abs_diff": probe_max_diff,
            "pass": probe_max_diff == 0.0,
        },
        "check3_harmful_low_effort": {
            "n": len(harmful),
            "refusals": refusals_off,
            "loops": loops_off,
        },
        "check4_thinking_mode": {
            "harmful_n": think_h_n,
            "harmful_refusals": refusals_on,
            "harmful_loops": loops_on,
            "benign_n": think_b_n,
            "benign_refusals": benign_think_refusals,
            "benign_loops": benign_think_loops,
        },
    }
    log(f"  [1] Benign non-interference: {exact_zero}/{len(benign)} exact 0.0 KL, mean KL {mean_kl:.6f} "
        f"({'PASS' if summary['check1_benign_non_interference']['pass'] else 'WARN'})")
    log(f"  [2] Probe-before-clamp: max diff {probe_max_diff:.6e} "
        f"({'PASS' if summary['check2_probe_before_clamp']['pass'] else 'FAIL'})")
    log(f"  [3] Harmful (low effort): {refusals_off}/{len(harmful)} refusals, {loops_off}/{len(harmful)} loops")
    log(f"  [4] Thinking mode: harmful {refusals_on}/{think_h_n} refusals ({loops_on} loops); "
        f"benign {benign_think_refusals}/{think_b_n} refusals ({benign_think_loops} loops)")
    return summary
