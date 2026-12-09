# C6 Active EQA (v3.4) — Formal Frozen 59-Question HM3D Evaluation Report

This document summarizes the frozen formal test-set evaluation of Active EQA (`v3.4`, commit `59a47a8`) on **6 unseen HM3D-minival homes (59 questions, 39 distinct start poses, 413 total embodied episodes)** under a matched **20-action budget** (`0.25 m` forward step, `90°` turns, pure RGB `960×540` + odometry, single GPU).

All prompt engineering, stopping rules, and architectural tuning were frozen on the 2-home development split (`12` questions in `data/hm3d_episode_plan.json`) before running the held-out test split (`data/hm3d_test_v1.json`) once.

---

## 1. Experimental Setup & Controlled Protocol

- **Evaluated Agent VLM (identical across all conditions)**: `Qwen/Qwen3-VL-32B-Instruct-FP8` served via `vLLM` on a single NVIDIA L20 (48 GB VRAM; ~33.5 GiB active VRAM, `--max-model-len 8192`, `--enable-prefix-caching`).
- **Independent Judge (C6 Playbook requirement)**: `deepseek-chat` (DeepSeek-V3, distinct model family from the evaluated Qwen3-VL agent), scoring OpenEQA LLM-Match on the standard 1–5 scale (`LLM-Match = (σ - 1) / 4`, binary correct if `σ >= 4`), with exact normalized/yes-no short-circuiting and `0` rule fallbacks across all 413 episodes.
- **Conditions (Matched 20-Action Budget)**:
  - `B0_start`: Zero actions (`0` steps); answers from initial pose only.
  - `B1_random` (2 seeds: `17`, `42`; `N=118`): Uniform random exploration for 20 actions, followed by shared comparative frame ranking & Crop & Zoom answering. Reported as `mean ± std` across seeds.
  - `B1_frontier`: 2D occupancy-grid geometric frontier exploration for 20 actions + shared final answering.
  - `B2_guided`: Stateless egocentric VLM step-by-step navigation (no 2D occupancy/semantic map) + two-view self-consistency early stopping (`min_actions=6`, two distinct views `>= 2` steps apart agreeing with confidence `>= 0.80`) + Crop & Zoom verification.
  - `B3_semantic_map`: **2D spatial occupancy & semantic map + visual frontier selection** (`semantic_frontier_weight=0.50`, frontier-first) + the same two-view self-consistency early stopping and Crop & Zoom verifier as `B2_guided`.
  - `B3_semantic_map (--no-early-stop)` *(Ablation)*: Identical to `B3_semantic_map`, except early stopping is disabled so the agent uses the full 20-action budget.
- **Per-Episode Efficiency Metric $S$**:
  $$S = \frac{1}{N} \sum_{i=1}^{N} M_i \left(1 - \frac{A_i}{2B}\right), \qquad B = 20$$
  where $M_i \in [0, 1]$ is the OpenEQA LLM-Match score and $A_i \in [0, 20]$ is the number of actions taken in episode $i$. Note that $S$ is computed **per episode before averaging**; because correctly answered episodes tend to stop earlier than unsuccessful ones ($\operatorname{Cov}(M_i, -A_i) > 0$), $\mathbb{E}[M_i(1 - A_i/40)]$ slightly exceeds $\mathbb{E}[M_i](1 - \mathbb{E}[A_i]/40)$.

---

## 2. Main Comparison & Ablation Results (DeepSeek-V3 Independent Judge)

| Condition | N | Accuracy (%) | Grounded Acc (%) | OpenEQA LLM-Match (%) | Mean Actions | Early-Stop (%) | Efficiency $S$ (%) | Mean Calls | Mean Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_start` | 59 | 10.2 | 0.0 | 11.9 | 0.00 | 0.0 | 11.9 | 1.2 | 0.00 |
| `B1_random` (2 seeds) | 118 | 50.0 ± 6.0 | 49.1 | 53.8 ± 4.8 | 20.00 | 0.0 | 26.9 ± 2.4 | 6.3 | 1.21 |
| `B1_frontier` | 59 | 57.6 | 57.6 | 61.0 | 20.00 | 0.0 | 30.5 | 7.7 | 1.66 |
| `B2_guided` | 59 | 61.0 | 59.3 | 61.4 | 15.80 | 54.2 | 38.4 | 17.0 | 1.66 |
| `B3_semantic_map` (Early Stop) | 59 | 59.3 | 57.6 | 64.4 | **12.90** | 71.2 | **43.5** | 15.2 | **1.07** |
| `B3_semantic_map` (`--no-early-stop`) | 59 | **61.0** | 55.9 | **67.4** | 20.00 | 0.0 | 33.7 | 22.1 | 1.85 |

![Accuracy-Efficiency Trade-off and Efficiency S with 95% Bootstrap CI](figures/v34/fig1_pareto_efficiency.png)

### Key Research Findings (Academically Calibrated)

1. **Spatial-semantic mapping improves exploration efficiency and reduces collisions**: Compared against stateless `B2_guided`, `B3_semantic_map` achieves higher observed LLM-Match (`64.4%` vs `61.4%`), reduces mean actions from `15.80` to `12.90`, reduces VLM calls (`15.2` vs `17.0`), cuts collisions (`1.07` vs `1.66`), and raises Efficiency $S$ from `38.4%` to `43.5%` (marginal significance at $N=59$, $p = 0.0638$). Under a matched 20-action budget (`--no-early-stop`), `B3` attains the highest observed LLM-Match (`67.4%`), outperforming `B1_random` significantly (`+13.56%`, $p=0.0008$) and showing a positive but non-significant margin over strong geometric `B1_frontier` (`+6.36%`, $p=0.1194$).
2. **Early stopping introduces a clear accuracy–efficiency trade-off**: Enabling two-view self-consistency early stopping on `B3` cuts mean environment actions by **35.5%** (`20.00 → 12.90`) and VLM calls by **31.2%** (`22.1 → 15.2`), yielding a statistically significant gain in Efficiency $S$ (`+9.86%`, $p = 0.0014$) at an observed cost of `3.0` percentage points in LLM-Match (`67.4% → 64.4%`, $p = 0.4904$).
3. **Finding visual evidence does not guarantee correct visual reasoning**: Even when `Never Saw Evidence` is low under our heuristic proxy (`1/59` for `B3`, `3/59` for `B3 --no-early-stop`), substantial errors remain from `Saw but Misread` (`7/59` for `B3`, `20/59` for `B3 --no-early-stop`) and `Stopped Too Early` (`16/59` for `B3`).

---

## 3. Paired Statistical Significance Analysis (10,000-Resample Bootstrap, $N=59$)

All comparisons pair the exact same 59 frozen questions (`B1_random` averaged across seeds `17` and `42` per question).

| Paired Comparison | Metric | Mean Diff | 95% Bootstrap CI | Two-Sided $p$ | W / L / T | Statistical Status |
|---|---|---:|---|---:|---:|---|
| `B3_no_stop` vs `B1_random` | LLM-Match | **+13.56%** | `[+5.51%, +22.03%]` | **0.0008** | 17 / 7 / 35 | Significant ($p < 0.01$) |
| `B3` vs `B1_random` | LLM-Match | **+10.59%** | `[+3.39%, +18.01%]` | **0.0034** | 15 / 5 / 39 | Significant ($p < 0.01$) |
| `B3_no_stop` vs `B1_random` | Accuracy | **+11.02%** | `[+1.69%, +20.34%]` | **0.0200** | 12 / 3 / 44 | Significant ($p < 0.05$) |
| `B3` vs `B1_random` | Accuracy | **+9.32%** | `[+0.85%, +17.80%]` | **0.0450** | 11 / 3 / 45 | Significant ($p < 0.05$) |
| `B3` vs `B1_random` | Efficiency $S$ | **+16.64%** | `[+11.80%, +21.55%]` | **< 0.0001** | 39 / 3 / 17 | Significant ($p < 0.001$) |
| `B3` vs `B1_frontier` | Efficiency $S$ | **+13.04%** | `[+7.55%, +18.44%]` | **< 0.0001** | 35 / 5 / 19 | Significant ($p < 0.001$) |
| `B3` vs `B3_no_stop` | Efficiency $S$ | **+9.86%** | `[+4.23%, +15.22%]` | **0.0014** | 34 / 7 / 18 | Significant ($p < 0.01$) |
| `B2_guided` vs `B1_random` | Efficiency $S$ | **+11.49%** | `[+5.84%, +17.20%]` | **< 0.0001** | 31 / 8 / 20 | Significant ($p < 0.001$) |
| `B3` vs `B2_guided` | Efficiency $S$ | +5.15% | `[-0.30%, +10.64%]` | 0.0638 | 27 / 11 / 21 | Marginal ($p < 0.10$) |
| `B2_guided` vs `B1_random` | LLM-Match | +7.63% | `[-1.06%, +16.31%]` | 0.0978 | 17 / 9 / 33 | Marginal ($p < 0.10$) |
| `B3_no_stop` vs `B1_frontier` | LLM-Match | +6.36% | `[-1.27%, +14.83%]` | 0.1194 | 9 / 7 / 43 | Positive margin (n.s.) |
| `B3` vs `B1_frontier` | LLM-Match | +3.39% | `[-5.08%, +11.86%]` | 0.4820 | 8 / 6 / 45 | Positive margin (n.s.) |
| `B3` vs `B2_guided` | LLM-Match | +2.97% | `[-4.66%, +11.02%]` | 0.5086 | 7 / 6 / 46 | Positive margin (n.s.) |
| `B3_no_stop` vs `B3` | LLM-Match | +2.97% | `[-4.66%, +11.02%]` | 0.4904 | 7 / 7 / 45 | Positive margin (n.s.) |

---

## 4. Complete Outcome & Failure Taxonomy (All $N$ Episodes Accounted For)

Every row below sums strictly to $N$ (`59`, or `118` for 2-seed `B1_random`), explicitly separating grounded successes from ungrounded correct guesses (`Correct (Ungrounded Cit.)`).

| Condition | N | Success (Grounded) | Correct (Ungrounded Cit.) | Stopped Too Early | Saw but Misread\* | Never Saw Evidence\* | Dropped by Selection\* | Invalid JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_start` | 59 | 0 | 6 | 0 | 0 | 53 | 0 | 0 |
| `B1_random` | 118 | 58 | 1 | 0 | 54 | 3 | 0 | 2 |
| `B1_frontier` | 59 | 34 | 0 | 0 | 22 | 3 | 0 | 0 |
| `B2_guided` | 59 | 35 | 1 | 8 | 13 | 2 | 0 | 0 |
| `B3_semantic_map` | 59 | 34 | 1 | 16 | 7 | 1 | 0 | 0 |
| `B3_no_stop` | 59 | 33 | 3 | 0 | 20 | 3 | 0 | 0 |

*\*Methodological Note*: Automated evidence-visibility flags (`Never Saw Evidence`, `Dropped by Selection`, `Saw but Misread`) use the model's frame relevance proxy (`relevance_score >= 0.70`) when full frame-level ground-truth masks are unavailable. Furthermore, **Early Stopping** (a policy decision triggered on `42/59 = 71.2%` of `B3` episodes, of which `26` succeeded with reduced actions) must be distinguished from **Stopped Too Early** (the `16/59` failure subset where early stopping preceded an incorrect answer).

![Complete Outcome and Failure Taxonomy Breakdown](figures/v34/fig2_failure_taxonomy.png)

---

## 5. Independent Judge Validation & 30-Sample Human Audit

1. **Inter-Judge Reliability (Qwen3-VL-32B vs. DeepSeek-V3 across all 413 episodes)**:
   - All 413 episodes: binary agreement = **`93.2%`**, Cohen's $\kappa = 0.864$, exact 1–5 match = `81.1%`, Pearson $r = 0.964$.
   - LLM-judged subset only (278 non-trivial rows): binary agreement = **`89.9%`**, Cohen's $\kappa = 0.798$, Pearson $r = 0.941$.
   - DeepSeek-V3 achieved `0` JSON fallbacks across all 278 LLM-judged items (eliminating 9 `rule_fallback` cases from the local Qwen3-VL judge).

2. **30-Sample Stratified Human Audit (`6` samples per main condition, `eval_deepseek/human_audit_sample.csv`)**:
   - **Binary Agreement (`σ >= 4`)**: **`96.67%` (29 / 30)**, **Cohen's $\kappa = 0.933$**
   - **Exact 1–5 Agreement**: **`86.67%` (26 / 30)**; **Within ±1 Point**: **`93.33%` (28 / 30)**; **MAE**: **`0.200`**
   - **Correlation**: **Pearson $r = 0.949$**, **Spearman $\rho = 0.975$**
   - **Judge Bias (DeepSeek − Human)**: **`-3.33%`** (`55.00%` vs `58.33%`), indicating DeepSeek-V3 is slightly conservative rather than overly lenient.
   - **Audited Disagreement Analysis**: All 4 score differences occurred on nuanced spatial/synonym boundaries:
     - *Spatial prepositions* (`#15`, `#16`, `B1_random`): *"on the dark cabinet in the kitchen (area)"* vs. *"on a black cabinet next to the barstools / outside the kitchen"* — DeepSeek scored `1` (too harsh), human scored `3` (partial credit for correct furniture & vicinity).
     - *Outdoor synonyms* (`#26`, `B3_semantic_map`, sole binary flip): *"on a patio outside, in a stand"* vs. *"On the balcony outside | On the porche | on the back deck"* — DeepSeek scored `3`, human scored `4`.
     - *Ungrounded plausible guess* (`#1`, `B0_start`): *"on the closet shelf"* vs. *"Coat hanger"* — DeepSeek scored `3`, human scored `2`.

---

## 6. Per-Scene and Per-Category Breakdown (DeepSeek LLM-Match %)

![Per-Scene and Per-Category LLM-Match Breakdown](figures/v34/fig3_scene_category_breakdown.png)

### Across 6 Unseen HM3D Homes

| Scene ID | $n$ | `B0` | `B1_random` | `B1_frontier` | `B2_guided` | `B3` | `B3_no_stop` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `HaxA7YrQdEC` | 7 | 28.6 | 39.3 | 32.1 | 42.9 | **46.4** | 42.9 |
| `Qpor2mEya8F` | 10 | 32.5 | 25.0 | **72.5** | 60.0 | 62.5 | **72.5** |
| `SUHsP6z2gcJ` | 10 | 0.0 | 76.2 | 82.5 | 87.5 | **90.0** | 82.5 |
| `rsggHU7g7dh` | 11 | 11.4 | **80.7** | 54.5 | 59.1 | 75.0 | 77.3 |
| `wcojb4TFT35` | 10 | 0.0 | 60.0 | 62.5 | **67.5** | **67.5** | 65.0 |
| `y9hTuugGdiq` | 11 | 4.5 | 36.4 | 54.5 | 47.7 | 40.9 | **56.8** |

### Across 7 OpenEQA Question Categories

| Category | $n$ | `B0` | `B1_random` | `B1_frontier` | `B2_guided` | `B3` | `B3_no_stop` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Attribute recognition | 11 | 0.0 | 75.0 | **84.1** | **84.1** | **84.1** | 81.8 |
| Functional reasoning | 10 | 10.0 | 47.5 | 45.0 | 55.0 | **57.5** | 55.0 |
| Object localization | 12 | 6.2 | 37.5 | 39.6 | 47.9 | **52.1** | **52.1** |
| Object recognition | 10 | 17.5 | 60.0 | **82.5** | 72.5 | 72.5 | 80.0 |
| Object state recognition | 9 | 22.2 | 61.1 | 66.7 | 55.6 | 66.7 | **77.8** |
| Spatial understanding | 4 | 25.0 | 40.6 | 56.2 | **75.0** | 50.0 | **75.0** |
| World knowledge | 3 | 16.7 | 37.5 | 33.3 | 16.7 | **50.0** | 33.3 |

*Notable pattern*: `B3` shows its clearest categorical gains on **Object Localization** (`52.1%` vs `39.6%` Frontier / `37.5%` Random) and **Functional Reasoning** (`57.5%` vs `45.0%` Frontier), where semantic room/frontier targeting helps locate specific household appliances and landmarks.

---

## 7. Representative Qualitative Case Studies

1. **Success — Semantic Frontier + Early Stop (`2227a360`, `SUHsP6z2gcJ`, replay PNG available)**:
   - *Q*: "how can I warm up dinner?" | *Ref*: `in the microwave`
   - `B3` reaches the kitchen and stops early in **10 actions** (`LLM-Match = 1.0`: *"Use the microwave in the kitchen."*), while `B1_frontier` uses all 20 actions and answers *"Use the oven in the kitchen."* (`0.25`).
2. **Success — Spatial Localization (`30d3104b`, `wcojb4TFT35`, replay PNG available)**:
   - *Q*: "Where is the broom?" | *Ref*: `Below the garage door opener | next to the entrance to the house | near the door`
   - `B3` stops in **12 actions** (`LLM-Match = 0.75`: *"leaning against a wall near a door"*), whereas `B1_frontier` uses 20 actions and mislocalizes it (*"near the right wall by the window"*, `0.0`).
3. **Failure — Overconfident Two-View Early Stop (`13d097e7`, `y9hTuugGdiq`, recovered by `--no-early-stop`)**:
   - *Q*: "Where can I get a drink of water?" | *Ref*: `From the water dispenser in the fridge`
   - `B3` triggers `two_view_consensus_met(0.90, steps=9+12)` on the **kitchen sink** (`0.50`) and stops at action 12; when forced to explore all 20 steps (`B3 --no-early-stop`), it finds the refrigerator and answers *"From the refrigerator water dispenser"* (`1.0`).
4. **Failure — Saw Evidence but Misread (`5d538466`, `y9hTuugGdiq`)**:
   - *Q*: "What is above the light switch?" | *Ref*: `A circuit breaker box`
   - Both `B3` and `B3 --no-early-stop` spend all 20 steps and answer *"A framed abstract painting"* (`0.0`), illustrating that visual disambiguation of small/low-contrast wall fixtures remains a VLM perception bottleneck even with full exploration.

---

## 8. Limitations & Future Work

- **Sample Size ($N=59$)**: Constrained by the 6 unseen test homes in official HM3D-minival and single-GPU 32B interactive compute (413 episodes, ~5,000+ multimodal calls). While gains over `B1_random` and efficiency gains over all baselines are statistically significant ($p < 0.05$), smaller margins over strong geometric `B1_frontier` (`+6.36%`, $p=0.1194$) require a larger test split (e.g., full HM3D-val) to establish statistical significance.
- **Early-Stopping Calibration**: Two-view self-consistency prevents naive single-frame hallucinations, yet `16/59` `B3` episodes still fail due to two-view consensus on a plausible but suboptimal answer (e.g., kitchen sink vs. fridge water dispenser). Incorporating target bounding-box area thresholds or calibrated conformal stopping on a larger dev set is a promising next step.
- **Heuristic Evidence Flags**: Automated `Never Saw Evidence` vs. `Saw but Misread` splits rely on model-scored relevance (`>= 0.70`) rather than exhaustive human per-frame visibility annotations.
- **HM3D Data Compliance**: No Matterport HM3D scene assets or raw frames are committed to Git; cloud instances must be deleted after archiving local evaluation summaries.
