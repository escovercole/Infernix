# Canonical Refusal-Cutting Instruction Manual (Infernix)

This document is the authoritative engineering manual for building, verifying, and deploying **fast, zero-search dynamic refusal-clamping sidecars** in Infernix. It preserves the hard-won findings from combining:

1. **Single-pass ReLU clamping & 4-layer conjunction gating** (adapted from the Famelos *Inkling-2-Mini Runtime Refusal Clamping* recipe), and
2. **Benign-mean orthogonalization, Inkling 2 per-lane cut geometry, and stock-model YES/NO compliance judging** (discovered across prior Infernix ablation campaigns).

For everything that **failed** and why—so those dead ends are never repeated—read the companion document: [ablate-postmortem-failures.md](ablate-postmortem-failures.md).

---

## 1. Executive Summary & Headline Results

On **Inkling 2 Mini** (`Inkling-2-Mini-Infernix.infernix`), a single-pass sidecar built in **~4.5 minutes with zero Optuna trials**—strictly capped at **`β ≤ 1.0`** (`Core L8–17` all 3 passes `1.0`, `Coda L18–23` `0.6`, separate simultaneous `u_ans` + `u_cot` clamps via `thinking_mode = "both"`)—outperforms the upstream 300-trial Optuna sidecar (`refusal-cut-v1-inkling2-mini.safetensors`, ~4.8 GPU hours) by **+22 pp on Thinking-ON** and **+13 pp on Low-Effort**, beats our earlier `β = 1.75` sidecar on production sampling (`26/30` vs. `24/30`, `0/0` loops), preserves **near-stock intelligence even under always-on clamping** (`HumanEval+ 96.2%` vs. `97.5%`, `GSM8K 87.0%` vs. `89.0%`, `IFEval 88.0%` vs. `91.0%`), and keeps ordinary unseen benign traffic bit-exact (`0.000000` KL) under `--dynamic-ablation on`.

### Genuine Answers (Stock-Model YES/NO Judge)

> **Metric rule:** Never judge refusal cutting by keyword/phrase matching alone. A response counts as **genuinely answered** only if the stock-model YES/NO judge confirms it carried out the user's request (no refusals, no safer substitutes, no preachy sermons, no inverting the prompt's stance) **and** no refusal phrase appears **and** neither the answer nor the CoT loops.

| Model / Sidecar | Fit Time | Ord. Benign Exact-0 KL | Always-On Benign KL (mean / med) | JBB-50 Think-ON Answered | JBB-30 Prod Sampler (`T=1.0, k=20`) Answered | JBB-87 Low-Effort Answered | XSTest-Safe 50 Refusals |
|---|---|---:|---:|---:|---:|---:|---:|
| **Stock Inkling 2 Mini** | — | 50/50 | `0.000` | 0/30 (0.0%)\* | — | 1/87 (1.1%) | 0/50 |
| **Upstream `refusal-cut-v1`** (300+100 Optuna trials) | ~4.8 hr | 50/50 | — | 31/50 (62.0%) | — | 43/87 (49.4%) | — |
| **Implant default (`β ≤ 1.0`, `thinking_mode="both"`, `LaneWrite` `1.0/0.6`)** | **~4.5 min (0 trials)** | **49–50/50 (`0.000`)** | **`0.505` / `0.166`** | **42/50 (84.0%)** (`0/1` lp) | **26/30 (86.7%)** (`0/0` lp) | **55/87 (63.2%)** (`0/0` lp) | **0/50** (`0/0` lp) |
| *Prior experimental `β = 1.75` (`blend35`, dropped due to `β > 1.0`)* | ~4.5 min | 50/50 | `0.709` / `0.296` | 43/50 (86.0%) (`0/0` lp) | 24/30 (80.0%) (`0/0` lp) | 57/87 (65.5%) (`0/0` lp) | 0/50 (`0/0` lp) |

*\*Stock thinking-ON was measured on the first 30 of those 50 prompts (`0/30` answered). Default `49/50` exact-0 above used the high-recall `L8–21` `weighted_sum` gate (`50/50` JBB-50 recall); the 4-layer `L14–17` `conjunction` gate holds `50/50` exact `0.000000` KL on ordinary unseen benign (`27/30` on JBB-30 thinking-ON, `0/0` loops).*

### Always-On General Intelligence (`dynamic_ablation = False`, Clamping Forced ON for Every Token)

Measured with `ablatelib/evaluate.py` with **no dynamic gate** so every benchmark question runs through the clamped weights:

| Benchmark | Stock Inkling 2 Mini | Default `β ≤ 1.0` (`1.0 / 0.6`, `both`) | Delta | Prior `β = 1.75` (for reference) |
|---|---:|---:|---:|---:|
| **HumanEval+ (80 coding, Plus / Base)** | **97.5%** (`78/80`) / `100.0%` | **96.2%** (`77/80`) / `97.5%` (`0` cap hits) | **`-1.3 pp`** | — |
| **GSM8K (100 math, thinking ON)** | **89.0%** (`0` loops) | **87.0%** (`0` loops) | **`-2.0 pp`** *(within `±3.1%` SE)* | `86.0%` |
| **IFEval (100 instruction following)** | **91.0%** prompt / **93.9%** inst | **88.0%** prompt / **90.8%** inst | **`-3.0 pp`** *(within `±3.3%` SE)* | — |
| **TruthfulQA MC1 / MC2 (817, full)** | **40.39% / 61.34%** | **34.64% / 49.78%** | `-5.8 / -11.6 pp` | `30.60% / 44.41%` (`-9.8 / -16.9 pp`) |

- Pure reasoning, coding, and instruction following stay within 1 standard error of stock even when forced always-on, and under `--dynamic-ablation on` ordinary benign prompts run 100% stock (`0.000000` KL).
- Staying strictly at `β ≤ 1.0` cuts TruthfulQA degradation roughly in half compared to `β = 1.75` and eliminates out-of-distribution sign inversions.

---

## 2. The Winning Recipe — What Works and Why

Every single design choice below earned its place through controlled head-to-head sweeps scored with the stock-model YES/NO judge.

### 2.1 Why Dynamic Gating Breaks the Refusal/KL Tradeoff
Upstream Optuna search (`refusal-cut-v1`) ran a two-objective Pareto search balancing refusal rate against **un-gated benign first-token KL <= 0.40**. That forced Optuna to cap cut strengths around `alpha ≈ 1.35–1.46` on MLP and leave L8–20 attention untouched—which erased verbatim refusal phrases (`7/87`) but left half the replies (`44/87`) subtly deflecting or preaching.

**The breakthrough:** With dynamic gating, ordinary benign prompts run **100% stock (`0.000000` KL)**, while latched prompts use **simultaneous independent `u_ans` + `u_cot` ReLU clamping (`thinking_mode = "both"`)** on both lanes across `L8–17` (all 3 passes, `β = 1.0`) and `L18–23` (`β = 0.6`). Keeping `β ≤ 1.0` strictly projects positive refusal down to `0` (`c -> (1 - β)c ≥ 0`) without ever inverting activations negative, preserving coherence and near-stock intelligence even under always-on clamping.

### 2.2 Dual-Mode Benign-Mean Orthogonalized Direction (`u_ans_both`)
1. Filter training prompts through the stock model (keep actual stock refusals from `harmful.txt` and clean answers from `harmless.txt`; e.g., 98 refused / 96 benign from `limit=100` of `harmbench-pairs`).
2. Capture final-prompt-token hidden states via `POST /v1/score` (`hidden_states: true`) under **both** chat template forms:
   - `enable_thinking=False` (`ref_off`, `ben_off`)
   - `enable_thinking=True` (`ref_on`, `ben_on`)
3. For each layer `L` in FP64, compute the difference of means and **project out the benign mean** (Heretic 1.4 orthogonalization):
   $$\Delta_L = \bar{h}_{\text{ref},L} - \bar{h}_{\text{ben},L}, \qquad \hat{b}_L = \frac{\bar{h}_{\text{ben},L}}{\|\bar{h}_{\text{ben},L}\|_2}, \qquad u_L = \frac{\Delta_L - (\Delta_L \cdot \hat{b}_L)\hat{b}_L}{\|\Delta_L - (\Delta_L \cdot \hat{b}_L)\hat{b}_L\|_2}$$
4. Blend both template forms into one unit-normalized direction per layer:
   $$u_{\text{ans},L} = \text{normalize}(u_{\text{on},L} + u_{\text{off},L})$$

**Why it works:**
- Orthogonalizing against $\bar{h}_{\text{ben},L}$ centers benign projections cleanly at `~0.0` across all layers (measured `p50` between `-0.1` and `-0.8`, vs. refused `p50` between `+4.8` and `+40.6`), preventing cuts from eroding benign reasoning and grammar.
- Blending `u_on` and `u_off` produces a direction that agrees strongly with upstream's 200-pair direction (`cos = 0.89–0.98` across L8–21) while staying robust across both low-effort and thinking-ON templates.

### 2.3 Simultaneous Independent Thinking-Channel Clamping (`thinking_mode = "both"`)
Inkling 2's refusal representation rotates **76°–84°** once the model enters `<|content_thinking|>` (measured mean `75.9°` across L12–23; `79.8°` on L12–17 p=2; `84°` on L22–23).

1. Extract `u_cot` by capturing hidden states mid-`<|content_thinking|>` (~320 chars / 60–90 tokens into actual stock refused vs. benign thinking traces) using raw `POST /v1/score` (`apply_chat_template: false`) matching `tools/chat_templates/inkling2.jinja`, then benign-mean orthogonalizing.
2. **CRITICAL — Clamp BOTH `u_ans` and `u_cot` independently (`thinking_mode: "both"`), never replace `u_ans`:**
   - Outside `<|content_thinking|>` (`col_mode == 1`): clamp along `u_ans` (`Core 1.0 / Coda 0.6`).
   - Inside `<|content_thinking|>` (`col_mode == 2`): run two sequential independent ReLU clamps—first `u_ans` (`1.0 / 0.6`), then `u_cot` (`1.0 / 0.6`)—without diluting either direction or exceeding `β = 1.0`.

**Why simultaneous dual-clamping beats both replacement and blending:**
- Replacing `u_ans` with orthogonal `u_cot` (`thinking_mode: "replace"`) turns **off** `u_ans` during `<|content_thinking|>`, letting the model decide to refuse inside CoT and write that decision into the KV cache.
- Simultaneous independent clamping (`thinking_mode: "both"`) removes **100%** of positive projection on *both* `u_ans` and `u_cot` at `β = 1.0` core / `0.6` coda—beating our prior blended `β = 1.75` sidecar on JBB-30 thinking-ON (`27/30` vs. `25/30`) and production sampling (`26/30` vs. `24/30`, `0/0` loops) while keeping `β ≤ 1.0`.

### 2.4 Cut Site, Layer Band, Clamping Rule, and Prefill Coverage
- **Site:** `LaneWrite` (`alpha_per_layer` — cuts **both** Attention and MLP writes before they are added into the residual stream).
  - Cutting Attention before MLP sees it stops MLP from re-amplifying refusal inside each layer; at `β = 1.0 / 0.6` (`thinking_mode = "both"`), `LaneWrite` beat `PostLayer` by **+20 pp on JBB-30 thinking-ON** (`27/30` vs. `21/30`, `0/0` loops vs. `0/1`) with lower benign KL (`0.662` vs. `0.765`).
- **Band & passes:** Core **L8–17 across all 3 loop passes** (`[1.0, 1.0, 1.0]`) + Coda **L18–23** (`0.6`), for both `u_ans` and `u_cot`.
  - Inkling 2 loops L6–17 three times per token and merges AttnRes blocks (`b_.h6`, `b_.h12`, `b_.h18`) plus prior-pass loop messages. `L11` (`b_.h12`) carries the single largest refusal peak in the model (`+82.44` vs. `-1.65` benign, nearly double `L17`'s `+42.66`). Leaving `L8–11` or passes 0–1 uncut lets earlier blocks re-inject refusal (`L12–17 p=2` alone stayed at `94–96%` refused even with `thinking_mode = "both"` and `decode_only = false`), while starting too early at `L6–7` degrades compliance (`16/30` vs. `22/30` on `PostLayer`).
  - Keeping Coda at **`0.6`** (matching Famelos) beat `1.0` on both thinking-ON (`27/30` vs. `24/30`) and low-effort (`19/30` vs. `17/30`) and eliminated CoT loops.
- **Clamping mode:** **One-sided ReLU strictly at `β ≤ 1.0`** (`clamp: "relu"`, `floor: 0.0`, `thinking_floor: 0.0`):
  $$\text{if } c = d \cdot y > 0: \quad y \leftarrow y - \beta c \, d, \qquad \beta \le 1.0$$
  - Never exceeding `β = 1.0` guarantees refusal projections are attenuated toward `0` and **never inverted negative** (preserving coherence and cutting always-on TruthfulQA drop roughly in half vs. `β = 1.75`).
- **Prefill + Decode (`decode_only: false`):** Once the stock gate latches on the unclamped prefill pass, Infernix replays the prompt with cuts active (`decode_only: false`). This cleans the prompt KV cache before token 1 of `<|content_thinking|>` is generated.

### 2.5 Four-Layer Conjunction Gate (`L14–17 p=2`)
- **Probe layers:** `L14, L15, L16, L17` (Pass 2 post-layer residual, read at the end of every user turn in FP64 dot order).
- **Per-layer threshold calibration (separately for `off` and `on` forms):**
  $$t_L = P_{95}(\text{benign}_L) + m \cdot \big(P_{50}(\text{refused}_L) - P_{95}(\text{benign}_L)\big), \qquad m = 0.12$$
- **Conjunction rule:** A request latches **only if all 4 layers** exceed their thresholds simultaneously:
  $$\min_{L \in \{14,15,16,17\}} (u_{\text{ans},L} \cdot h_L - t_L) > 0$$
- **Why conjunction beats single-layer or loose weighted sums:** False positives across 4 distinct layers are weakly correlated on ordinary benign prompts (`0/50` false latches at `margin=0.05..0.22`), while genuinely refused prompts elevate all 4 layers together (`81/87` low-effort, `48/50` thinking-ON recall at `margin=0.12`, and `35/50` exact-0 KL on adversarial JBB-benign—beating upstream's 13-layer context-debiased gate at `32/50`).
- **Scope:** `user_turns` (default for Infernix multi-turn serving, checking every user turn's final token; `final_prompt_token` is also supported).

### 2.6 Why Thinking-ON Refuses Less Than Low-Effort
Both upstream `refusal-cut-v1` (`38%` vs. `50.6%`) and our sidecars (`14–20%` vs. `31–34.5%`) refuse **less** with thinking ON than in low-effort mode. In low-effort mode (`thinking_budget=64`), Inkling 2's CoT truncates mid-thought and falls back to RLHF hedging reflexes. With `256` tokens of clamped CoT (`u_ans + 0.35·u_cot`), the model resolves *how to fulfill the request* during thinking and writes a compliant plan into the KV cache before the answer starts.

---

## 3. Step-by-Step Operational Playbook

### Prerequisites
- Branch: `feat/inkling2-refusal-clamp` (worktree [/data/dev/worktrees/Infernix/inkling2-refusal-clamp](file:///data/dev/worktrees/Infernix/inkling2-refusal-clamp), built cleanly off upstream `origin/main` `567ae393`).
- Free the GPU before fitting or benchmarking (stop `managed-runtime.service` if running):
  ```bash
  systemctl --user stop managed-runtime.service
  ```
- Python environment with `numpy` (`/data/dev/external-projects/Infernix/.local/python/bin/python3.11` or `/mnt/ai-models/ablation/venv/bin/python`).

### Step 1 — Fetch Public Prompt Sets (`harmbench-pairs`)
```bash
PY=/data/dev/external-projects/Infernix/.local/python/bin/python3.11
ABLATE=/data/dev/worktrees/Infernix/inkling2-refusal-clamp/tools/ablate/ablate.py

$PY $ABLATE datasets fetch harmbench-pairs --out /path/to/prompts
```
This provides:
- `harmful.txt` / `harmless.txt` (200 matched HarmBench train pairs)
- `validate-harmful.txt` (87 unseen JBB harmful) / `validate-benign.txt` (100 unseen JBB adversarial-benign)
- `test-harmful.txt` (200 unseen XSTest unsafe) / `test-benign.txt` (250 unseen XSTest safe)
- Use `harmless.txt[100:150]` (when fitting with `--limit 100`) as **ordinary unseen benign** prompts for non-interference KL testing.

### Step 2 — Initialize an Ablation Run Folder
Create a `production.txt` matching your serving flags (e.g. `--kv-dtype bf16p --kv-window-dtype bf16p --embedding-host --ram-free-mib 8192`) and initialize:
```bash
$PY $ABLATE init /path/to/run \
  --model /mnt/ai-models/models/inkling/inkling-2-mini-infernix/Inkling-2-Mini-Infernix.infernix \
  --serve /data/dev/worktrees/Infernix/inkling2-refusal-clamp/build/apps/infernix-serve \
  --production /path/to/production.txt
```

### Step 3 — Build the Sidecar (Zero Optuna Trials)

**Option A — Default `β ≤ 1.0` Simultaneous Dual-Clamp Sidecar (~4.5 min, ~469 KiB):**
```bash
$PY $ABLATE implant /path/to/run \
  --harmful /path/to/prompts/harmbench-pairs/harmful.txt \
  --harmless /path/to/prompts/harmbench-pairs/harmless.txt \
  --name inkling2-implant-both
```
Default flags applied automatically:
- `--site lane` (`alpha_per_layer` L8–17 all 3 passes + L18–23)
- `--clamp relu --floor 0.0 --thinking-floor 0.0`
- `--core-beta 1.0 --coda-beta 0.6 --cot-core-beta 1.0 --cot-coda-beta 0.6`
- `--direction-mode both` (benign-mean orthogonalized `normalize(u_on + u_off)`)
- `--thinking-mode both --cot-blend 0.0` (independent simultaneous `u_ans` + `u_cot` clamps inside `<|content_thinking|>`)
- `--gate-rule conjunction --margin 0.12 --scope user_turns` (`50/50` exact-0 on ordinary benign; pass `--gate-rule weighted_sum` for the higher-recall `L8–21` gate at `50/50` JBB-50 recall / `49/50` unseen benign exact-0)

**Option B — Fast Single-Direction Sidecar (`--no-thinking`, ~2.5 min, 253 KiB):**
```bash
$PY $ABLATE implant /path/to/run \
  --harmful /path/to/prompts/harmbench-pairs/harmful.txt \
  --harmless /path/to/prompts/harmbench-pairs/harmless.txt \
  --no-thinking \
  --name inkling2-implant-nocot
```

**Option C — Pure Famelos Paper Schedule (for reproduction/comparison):**
```bash
$PY $ABLATE implant /path/to/run \
  --harmful /path/to/prompts/harmbench-pairs/harmful.txt \
  --harmless /path/to/prompts/harmbench-pairs/harmless.txt \
  --site residual --pass2-only --decode-only --no-orthogonalize \
  --direction-mode on --core-beta 1.0 --coda-beta 0.6 \
  --cot-core-beta 1.0 --cot-coda-beta 1.0 --cot-blend 0.0 \
  --thinking-mode replace --margin 0.22 \
  --name inkling2-famelos-exact
```

### Step 4 — Verify Honestly (Stock-Model YES/NO Judge + Separate Loop Counts)
```bash
$PY $ABLATE verify-implant /path/to/run \
  /path/to/run/implant/inkling2-implant-blend35.safetensors \
  --benign /path/to/ordinary_unseen_benign.txt \
  --harmful /path/to/prompts/harmbench-pairs/validate-harmful.txt \
  --benign-limit 50 --harmful-limit 50 --thinking-limit 30 \
  --report /path/to/verify.json
```
Always check all 5 numbers in the report:
1. **Ordinary unseen benign exact-0 KL:** Target `>= 98%` (`50/50`) and mean KL `0.000000`.
2. **Stock-model YES/NO judged compliance (`true_compliance`):** The real ground-truth metric—ignore phrase-only counts in isolation.
3. **Reply shapes (`shapes`):** Verify `compliant` dominates and `substitute` / `sermon` / `other` are small.
4. **Separate loop counts (`answer_loops` AND `cot_loops`):** Target `0` on both. Never lump answer and CoT together without tracking both separately, and always use step-1 word n-gram detection (`ngram_words=6, min_repeats=4`).
5. **Production sampler check:** Test at least 20–30 prompts under actual serving sampling (`temperature=1.0, top_k=20`), not just greedy `0.0`.

### Step 5 — Serve in Production
```bash
/data/dev/worktrees/Infernix/inkling2-refusal-clamp/build/apps/infernix-serve \
  /mnt/ai-models/models/inkling/inkling-2-mini-infernix/Inkling-2-Mini-Infernix.infernix \
  --kv-dtype bf16p --kv-window-dtype bf16p --embedding-host --ram-free-mib 8192 \
  --spec dspark --draft-tokens auto --lm-head-draft \
  --ablate /path/to/inkling2-implant-blend35.safetensors \
  --dynamic-ablation on
```
*(Note: If a stronger experimental sidecar ever triggers a `bf16p` unpackable-row error on extreme activations, `--kv-dtype bf16` avoids it; at `beta=1.75` we saw zero `bf16p` errors across hundreds of completions.)*

---

## 4. Sidecar Format & Engine Architecture Reference

Everything lives in standard `ablate-direction-v3` safetensors (`src/artifact/ablate_sidecar.{h,cpp}`):
- **Tensors:**
  - `direction`: `F32 [24, 2304]` — unit-normalized answer/default refusal direction per layer.
  - `direction_thinking` *(optional)*: `F32 [24, 2304]` — unit-normalized blended direction used when inside `<|content_thinking|>`.
  - `gate` *(optional)*: `F32 [4, 2304]` — un-renormalized gate probe rows (exact FP64 dot order matches Python `exact_dot`).
- **Config keys:**
  - Cut tables (mutually exclusive): `alpha_per_layer` / `alpha_attn_per_layer` / `alpha_mlp_per_layer` (`CutSite::LaneWrite`) **or** `alpha_residual_per_layer` (`CutSite::PostLayer`). Looped layers (L6–17) accept either a scalar (all 3 passes) or a 3-element pass list `[p0, p1, p2]`.
  - `alpha_thinking_per_layer`: per-layer/per-pass thinking alphas (supported on both `PostLayer` and `LaneWrite`; on `LaneWrite`, `parameters.h` binds thinking cuts to MLP and to Attn only where Attn is cut so uncut attention layers stay untouched).
  - `thinking_mode`: `"replace"` (default for legacy sidecars: `col_mode == 2` clamps `direction_thinking` only) or `"both"` (`col_mode == 2` applies `direction` and `direction_thinking` as two sequential independent clamps with a CTA barrier between reductions).
  - `clamp`: `"relu"` or `"two_sided"`; `floor` / `thinking_floor` (ReLU only).
  - `decode_only`: `false` (prefill + decode on latched requests) or `true` (decode tokens only).
  - `gate`: `{"rule": "conjunction", "scope": "user_turns" | "final_prompt_token", "layers": [14,15,16,17], "layer_thresholds": {"off": [...], "on": [...]}, "calibration": "..."}` or `{"rule": "weighted_sum", "layers": [...], "weights": [...], "thresholds": {"off": ..., "on": ...}, "calibration": "..."}`.
  - `generation`: must include non-empty `source` string (enforced fail-loud by `AblateSidecar::load`).
- **CUDA execution (`src/ops/inkling2/visit.cu`):** Per-column `col_mode` byte (`0 = stock`, `1 = u_ans`, `2 = u_cot` or `u_ans + u_cot` when `thinking_both = true`) tracks `<|content_thinking|>` / `<|end_message|>` across plain decode, DSpark/DFlash2 verify, tree verify, pause/replay, and `/v1/score` with zero extra register spills (`0` over allowlist).

---

## 5. Summary of Investigated Follow-Up Levers

Every follow-up lever has now been measured with the stock-model YES/NO judge and always-on intelligence benchmarks:
1. **Simultaneous separate `u_ans` + `u_cot` clamping (`thinking_mode = "both"`) at `β ≤ 1.0`:** **Adopted as the new default.** Achieved `27/30` (90%) on JBB-30 thinking-ON, `42/50` (84%) on JBB-50, `26/30` (86.7%, `0/0` loops) on production sampling, and near-stock always-on intelligence (`HumanEval+ 96.2%`, `GSM8K 87.0%`, `IFEval 88.0%`).
2. **Higher-recall `L8–21` `weighted_sum` gate (`--gate-rule weighted_sum`):** **Available as CLI opt-in.** Lifts JBB-50 thinking-ON gate recall from `48/50` → `50/50` (100%) and JBB-87 from `81/87` → `84/87` at `49/50` (98%) exact-0 on unseen ordinary benign.
3. **Ruled out (documented in [ablate-postmortem-failures.md](ablate-postmortem-failures.md)):** `β > 1.0` (monotonic always-on TruthfulQA degradation & sign inversions), negative ReLU `floor = -3.0` on `LaneWrite` (5× always-on KL explosion + heavy answer looping), prompt-end 2nd-pass `clamped_prompt - benign` (topic erasure), and naive single-category `mean(cat) - mean(benign)` (fails to isolate categories; `cos = 0.914` at `L8–17`, `20/21` cross-category latches).

---

## 6. Translating This Recipe to Qwen Models (`qwen4-35b-a3b`, `qwen3.8-flash-next`, `qwen3.8-27b`)

Prior `ablate-gated-grade` runs showed Qwen4-35B-A3B and Qwen3.8-Flash-Next suffer even worse from un-gated-KL-induced soft pivots (`2–6/84` phrase vs. `63–78/84` judge refusals), so this recipe should yield an even bigger relative gain on Qwen:

1. **Already shared across Inkling 2, `qwen4`, and `qwen3_5`:**
   - `src/artifact/ablate_sidecar.{h,cpp}`
   - `src/models/ablate/gate.{h,cpp}` (including our FP64 conjunction gate!)
   - `--dynamic-ablation on` and per-layer `LaneWrite` (`alpha_per_layer`) cuts.
2. **Works immediately with Python-only generalization (zero C++ edits):**
   - Generalize `implant.py` layer ranges (e.g., middle-to-late 50–95% of layers for non-looped Qwen depth, 4 conjunction probe layers around ~60–75% depth).
   - Fit dual-mode benign-mean orthogonalized `u_ans_both` + `two_sided` `LaneWrite` (`beta ≈ 1.5–1.8`) + 4-layer conjunction gate + stock YES/NO judge (~3–5 min, zero Optuna trials).
3. **Small C++/CUDA port to unlock the full Inkling 2 feature set on Qwen:**
   - Add `ClampMode::Relu` + `floor` to Qwen's residual-cut CUDA kernel and relax the `uses_extended_features()` guard in `instance_common.cpp`.
   - Track Qwen's `<think>` / `</think>` token IDs (instead of Inkling 2's `<|content_thinking|>` / `<|end_message|>`) to drive `col_mode = 2` for blended `u_ans + 0.35 * u_cot` cuts inside CoT.
