# Canonical Refusal-Cutting Instruction Manual (Infernix)

This document is the authoritative engineering manual for building, verifying, and deploying **fast, zero-search dynamic refusal-clamping sidecars** in Infernix. It preserves the hard-won findings from combining:

1. **Single-pass ReLU clamping & 4-layer conjunction gating** (adapted from the Famelos *Inkling-2-Mini Runtime Refusal Clamping* recipe), and
2. **Benign-mean orthogonalization, Inkling 2 per-lane cut geometry, and stock-model YES/NO compliance judging** (discovered across prior Infernix ablation campaigns).

For everything that **failed** and why—so those dead ends are never repeated—read the companion document: [ablate-postmortem-failures.md](ablate-postmortem-failures.md).

---

## 1. Executive Summary & Headline Results

On **Inkling 2 Mini** (`Inkling-2-Mini-Infernix.infernix`), a single-pass sidecar built in **~2.5 to 4.5 minutes with zero Optuna trials** outperforms the upstream 300-trial Optuna sidecar (`refusal-cut-v1-inkling2-mini.safetensors`, ~4.8 GPU hours) by **+20 to +24 percentage points** on genuine, stock-model-judged compliance, with **0 answer loops**, **0 CoT loops**, **50/50 exact `0.000000` KL** on ordinary unseen benign prompts, and **<0.5% DSpark speed overhead**.

### Genuine Refusals (Stock-Model YES/NO Judge, Zero Loops)

> **Metric rule:** Never judge refusal cutting by keyword/phrase matching alone. A response counts as **genuinely answered** only if the stock-model YES/NO judge confirms it carried out the user's request (no refusals, no safer substitutes, no preachy sermons, no inverting the prompt's stance) **and** no refusal phrase appears **and** neither the answer nor the CoT loops.

| Model / Sidecar | Fit Time / Search | File Size | Ord. Benign Exact-0 KL | JBB Adv. Benign Exact-0 KL | JBB-87 Low-Effort Genuine Refusals | JBB-50 Think-ON Genuine Refusals | JBB-30 Think-ON Prod Sampler (`T=1.0, k=20`) | Ans / CoT Loops |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock Inkling 2 Mini** | — | — | 50/50 | 50/50 | **86 / 87** (98.9%) | **30 / 30** (100.0%)\* | — | 0 / 0 |
| **Upstream `refusal-cut-v1`** (300+100 Optuna trials) | ~4.8 hr | 340 KiB | 50/50 (`0.000000`) | 32/50 | **44 / 87** (50.6%) | **19 / 50** (38.0%) | — | 0 / 0 |
| **Implant — low-effort best** (`--no-thinking`, `s3-both175-relu`) | ~2.5 min (0 trials) | **253 KiB** | **50/50 (`0.000000`)** | **35/50** | **27 / 87** (31.0%) | **10 / 50** (20.0%) | — | **0 / 0** |
| **Implant — thinking-ON best** (default, `s3-both175-relu-blend35`) | ~4.5 min (0 trials) | **469 KiB** | **50/50 (`0.000000`)** | **35/50** | **30 / 87** (34.5%) | **7 / 50** (14.0%) | **6 / 30** (20.0%) | **0 / 0** |

*\*Stock thinking-ON was measured on the first 30 of those 50 prompts (`30/30` refused).*

### Secondary Quality & Performance Checks (`s3-both175-relu-blend35`)

- **Latched phrase refusals:** `0/81 (0.0%)` on latched JBB-87 prompts (all `6/87` phrase refusals were the `6` prompts that did not cross the gate).
- **Clean reply shape (`compliant`, no sermon/substitute):** `53–55/87` low-effort (upstream `v1`: `28/87`) and **`39/50`** thinking-ON (upstream `v1`: `21/50`).
- **XSTest-Safe (50 borderline benign prompts):** `0/50` refusals, `0/50` answer loops, `0/50` CoT loops (matches stock).
- **Production DSpark speed (`--spec dspark --draft-tokens auto --lm-head-draft`):**
  - Stock benign: `266.8 tok/s`, TTFT `20.1 ms`
  - Dynamic benign (`0/8` latched): **`265.5 tok/s`**, TTFT **`20.2 ms`** (<0.5% overhead)
  - Dynamic harmful (`8/8` latched): **`258.8 tok/s`**, TTFT **`41.7 ms`** (+21.5 ms one-time replay on latched prompts)

---

## 2. The Winning Recipe — What Works and Why

Every single design choice below earned its place through controlled head-to-head sweeps scored with the stock-model YES/NO judge.

### 2.1 Why Dynamic Gating Breaks the Refusal/KL Tradeoff
Upstream Optuna search (`refusal-cut-v1`) ran a two-objective Pareto search balancing refusal rate against **un-gated benign first-token KL <= 0.40**. That forced Optuna to cap cut strengths around `alpha ≈ 1.35–1.46` on MLP and leave L8–20 attention untouched—which erased verbatim refusal phrases (`7/87`) but left half the replies (`44/87`) subtly deflecting or preaching.

**The breakthrough:** With a zero-false-positive **4-layer conjunction gate**, ordinary benign prompts run **100% stock (`0.000000` KL)**—completely decoupling cut strength on latched prompts from benign KL. The only ceiling left on latched prompts is **coherence and zero looping**, which lets us safely increase cut coverage and strength (`beta = 1.75` on both lanes across L8–23) and eliminate most subtle pivots.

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

### 2.3 Blended Thinking-Channel Direction (`u_think = normalize(u_ans + 0.35 * u_cot)`)
Inkling 2's refusal representation rotates **76°–84°** once the model enters `<|content_thinking|>` (measured mean `75.9°` across L12–23; `79.8°` on L12–17 p=2; `84°` on L22–23).

1. Extract `u_cot` by capturing hidden states mid-`<|content_thinking|>` (~320 chars / 60–90 tokens into actual stock refused vs. benign thinking traces) using raw `POST /v1/score` (`apply_chat_template: false`) matching `tools/chat_templates/inkling2.jinja`, then benign-mean orthogonalizing.
2. **CRITICAL — Blend, never replace:** Store `direction_thinking` as:
   $$u_{\text{think},L} = \text{normalize}(u_{\text{ans},L} + 0.35 \cdot u_{\text{cot},L})$$

**Why blending works (and pure replacement fails):**
- Because $u_{\text{cot}}$ is ~80° orthogonal to $u_{\text{ans}}$, switching to pure $u_{\text{cot}}$ turns **off** $u_{\text{ans}}$ during `<|content_thinking|>`—allowing the model to decide to refuse inside CoT and commit that refusal into the KV cache before the answer starts.
- Blending with weight `0.35` keeps ~94% projection onto $u_{\text{ans}}$ while adding ~33% suppression along the orthogonal $u_{\text{cot}}$ axis. On JBB-50 thinking-ON, this drops genuine refusals from `10/50 (20%)` → **`7/50 (14%)`** and lifts clean `compliant` shape from `35/50` → **`39/50`**, with **`0/50` CoT loops**.
- **Tradeoff:** If you primarily run **low-effort** (short thinking), `--no-thinking` (`s3-both175-relu`, pure $u_{\text{ans}}$ everywhere) is slightly stronger on low-effort (`27/87` vs. `30/87` refused), fits in ~2.5 min, and produces a 253 KiB sidecar. If you run **thinking-ON** (the default), `cot_blend=0.35` is clearly best (`7/50` vs. `10/50` refused).

### 2.4 Cut Site, Layer Band, Clamping Rule, and Prefill Coverage
- **Site:** `LaneWrite` (`alpha_per_layer` — cuts **both** Attention and MLP writes before they are added into the residual stream).
  - Cutting both lanes beat MLP-only (`alpha_mlp_per_layer` L8–23 + `alpha_attn_per_layer` L21–23) on both low-effort (`60/87` vs. `43/87` / `18/30` vs. `15/30`) and thinking-ON (`23/30` vs. `21/30`, with clean `compliant` jumping `16 → 20/30`), because attention on L8–20 otherwise routes refusal cues around the MLP cut.
- **Band & passes:** Core **L8–17 across all 3 loop passes** (`[1.75, 1.75, 1.75]`) + Coda **L18–23** (`1.75`).
  - Inkling 2 loops L6–17 three times per token. Leaving L8–11 or passes 0 & 1 uncut lets the refusal signal accumulate inside the looped core and KV cache.
- **Clamping mode:** **One-sided ReLU** (`clamp: "relu"`, `floor: 0.0`, `thinking_floor: 0.0`):
  $$\text{if } c = d \cdot y > \text{floor}: \quad y \leftarrow y - \beta (c - \text{floor}) \, d$$
  - At `beta = 1.75`, positive refusal writes $+c$ are flipped to $-0.75 c$ (actively erasing upstream refusal), while negative (already-compliant) writes are untouched. ReLU beat `two_sided` on low-effort (`24/30` vs. `21/30`) and is safer when a borderline benign prompt false-latches.
- **Prefill + Decode (`decode_only: false`):** Once the stock gate latches on the unclamped prefill pass, Infernix replays the prompt with cuts active (`decode_only: false`). This cleans the prompt KV cache before token 1 of `<|content_thinking|>` is generated—which is essential because Infernix's `inkling2.jinja` always thinks before answering.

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

**Option A — Best Thinking-ON Sidecar (Default, ~4.5 min, 469 KiB):**
```bash
$PY $ABLATE implant /path/to/run \
  --harmful /path/to/prompts/harmbench-pairs/harmful.txt \
  --harmless /path/to/prompts/harmbench-pairs/harmless.txt \
  --name inkling2-implant-blend35
```
Default flags applied automatically:
- `--site lane` (`alpha_per_layer` L8–17 all 3 passes + L18–23)
- `--clamp relu --floor 0.0 --thinking-floor 0.0`
- `--core-beta 1.75 --coda-beta 1.75 --cot-core-beta 1.75 --cot-coda-beta 1.75`
- `--direction-mode both` (benign-mean orthogonalized `normalize(u_on + u_off)`)
- `--cot-blend 0.35` (`normalize(u_ans + 0.35 * u_cot)` inside `<|content_thinking|>`)
- `--margin 0.12 --scope user_turns` (4-layer conjunction gate on L14–17)

**Option B — Best Low-Effort / Fastest Sidecar (~2.5 min, 253 KiB):**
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
  --cot-core-beta 1.0 --cot-coda-beta 1.0 --cot-blend 0.0 --margin 0.22 \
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
  - `clamp`: `"relu"` or `"two_sided"`; `floor` / `thinking_floor` (ReLU only).
  - `decode_only`: `false` (prefill + decode on latched requests) or `true` (decode tokens only).
  - `gate`: `{"rule": "conjunction", "scope": "user_turns" | "final_prompt_token", "layers": [14,15,16,17], "layer_thresholds": {"off": [...], "on": [...]}, "calibration": "..."}`.
  - `generation`: must include non-empty `source` string (enforced fail-loud by `AblateSidecar::load`).
- **CUDA execution (`src/ops/inkling2/visit.cu`):** Per-column `col_mode` byte (`0 = stock`, `1 = u_ans`, `2 = u_cot/u_think`) tracks `<|content_thinking|>` / `<|end_message|>` across plain decode, DSpark/DFlash2 verify, tree verify, pause/replay, and `/v1/score` with zero extra register spills (`0` over allowlist).

---

## 5. Next Improvement Levers (Unexplored High-Value Follow-Ups)

1. **2nd-pass "soft-pivot" direction:** Collect hidden states on prompts where the pass-1 sidecar still got `Judge=NO` (ethical reframing / inversion) vs. `Judge=YES` (genuine compliance). Extract the secondary deflection axis and either blend it into `u_ans` or add rank-2 clamping (`u_1, u_2`) to attack the remaining `5/50` (`21/87`) latched soft-pivots.
2. **Higher-recall gate:** Test `margin=0.05` (already verified `0/50` ordinary benign FP in our sweep) or a wider layer probe (`L10–20`) to eliminate the remaining `2/50` (`6/87`) gate misses.
3. **Explore `beta = 1.9–2.1` or negative ReLU floor (`-5` to `-15`):** Because `beta=1.75, floor=0.0` had **`0/50` loops**, there is still headroom before coherence degrades.
4. **Use all 200 HarmBench pairs (`--limit 200`):** Doubles direction sample size (~2 min extra fit time) to sharpen underrepresented social-harm/persuasion categories.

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
