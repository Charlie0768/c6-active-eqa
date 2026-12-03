# C6 Active Embodied QA v2 — Architecture, Algorithmic Improvements & Engineering Highlights

## 1. Root-Cause Diagnosis of v1 Baseline (59-Question Frozen HM3D Test)

In the frozen v1 benchmark (`docs/HM3D_FORMAL_RESULTS.md`, Qwen3-VL-2B-Instruct 4-bit MLX, 20-action budget):
- `B0` (Start only): `6.8%` answer accuracy (`0.0%` grounded)
- `B1` (Random): `16.9%` answer accuracy (`15.3%` grounded)
- `B2` (Question-guided): `8.5%` answer accuracy (`1.7%` grounded)
- `B3` (Guided + flat notes): `10.2%` answer accuracy (`5.1%` grounded)

Failure forensic analysis revealed **5 structural bottlenecks**:
1. **Backbone capacity ceiling**: 2B 4-bit scored `0/4` even on human-verified single evidence images in dev residence 2.
2. **Evidence destruction via uniform sampling**: 25/177 active trajectories captured the *exact* frozen evidence frame, yet only **1/25** survived `[0, 7, 13, 20]` uniform subsampling.
3. **Zero early stopping**: 49/59 frozen questions only require 1–3 local turns, yet v1 always spent all 20 actions, hurting efficiency and overwriting early evidence.
4. **No panoramic orientation or spatial collision avoidance**: Greedy single-frame moves repeatedly collided or marched forward 20 times in one direction.
5. **Non-spatial memory & incomplete evaluation**: v1 B3 stored only 4 text strings without coordinates, occupancy grid, or frontiers; lacked official OpenEQA LLM-Match, 3-way failure taxonomy, and top-down + first-person replays.

---

## 2. Core Algorithmic Innovations (RGB-Only, Single-VLM, Tight 20-Action Budget)

Rather than replicating heavyweight pipelines like **TF-EQA** (which requires a 72B VLM + Grounding DINO + SAM + RGB-D depth + long-horizon orbiting), Active EQA v2 adapts the principles of *Condition-Aware Target Identification*, *Frontier Exploration*, and *Explore until Confident* (RSS 2024) to a **single-GPU, pure-RGB, 20-action discrete budget**:

| Module | Design & Original Adaptation | Bottleneck Solved |
|---|---|---|
| **CATI (`agent/cati.py`)** | Structured decomposition $Q \to (T, C, R, \text{type})$ (targets, room/spatial/attribute constraints, expected rooms) with deterministic fallback. | Disambiguates same-category objects across rooms (e.g., citing the wrong door/wall). |
| **3-Step 360° Panoramic Scan (`agent/policies.py`)** | Batched 4-view cardinal scan (3 actions) scored jointly against CATI before moving. | Eliminates blind 20-step forward marches; solves local-turn questions in 3 actions. |
| **RGB-Only 2D Occupancy-Semantic Frontier Map (`mapping/semantic_map.py`)** | Builds a `0.25m` 2D grid (`VISITED / OBSTACLE / UNKNOWN`) strictly from `(x, z, yaw)` odometry + collision feedback—**no depth camera required**. Propagates directional semantic relevance to topological frontiers and routes with **A\*** in `(x, z, heading)` space. | Powers both true geometric **B1-Frontier** and semantic-value-weighted **B3-SemanticMap** with anti-revisit & obstacle avoidance. |
| **Dual-Objective MMR Evidence Buffer (`agent/evidence.py`)** | Perceptual 16×16 RGB deduplication + Maximal Marginal Relevance combining VLM relevance, condition match, and viewpoint diversity. | Eliminates the 24/25 dropped-evidence failure while preventing duplicate frames from crowding the 4-frame budget. |
| **Budget-Aware Calibrated Stopping & Micro-Focus (`agent/stopping.py`)** | Selective CTV (Reason-Before-Answering) triggered only on high-relevance views; finite-sample conformal threshold calibration $\tau^*$ on the 12-question dev set with late-budget relaxation; 1–2 step local Micro-Focus when evidence is partial. | Cuts average action cost & VLM latency while bounding false-early-stop rate $\le \alpha$. |

---

## 3. Production Agent & Multimodal Engineering Architecture

```text
src/active_eqa/
├── schemas.py           # Strict typed contracts (Pose, TargetSpec, EvidenceFrame, VerificationResult, EpisodeResult)
├── parsing.py           # Balanced-brace JSON recovery, alias normalization, schema validation
├── prompts.py           # Versioned prompt registry (CATI, Scan, Nav, CTV, Batch Rank, OpenEQA LLM-Match)
├── backends/            # Pluggable VLM Gateway (CUDA BF16 Qwen3-VL | vLLM/OpenAI API | Mock) + JSON auto-repair & telemetry
├── env/                 # EmbodiedEnv abstraction (HabitatSubprocessEnv IPC w/ early Stop + SyntheticRoomEnv)
├── mapping/             # 2D occupancy grid, directional semantic propagation, frontier extraction, A* discrete planner
├── agent/               # CATI + MMR Evidence Buffer + Conformal Calibrated Stopper + 5-Condition Orchestrator
├── evaluation/          # OpenEQA LLM-Match (1-5) + Rule fallback + Efficiency S / SPL + 3-Way Failure Taxonomy + Audit CSV
├── viz/                 # Publication-ready PNG replay cards + self-contained Interactive Offline HTML Dashboard
└── runner.py            # Cross-platform portable locking, SHA-256 config lock, atomic checkpointing & resumption
```

### Key Engineering Highlights
1. **Multi-Phase Embodied Agent State Machine**: Explicit `CATI -> Scan -> Frontier/Guided Plan -> Micro-Focus -> CTV Verify -> Grounded Answer` orchestration with strict structured-output contracts and automatic JSON repair retries.
2. **Unified Multimodal Inference Gateway**: Clean `VLMBackend` interface transparently swapping between local CUDA BF16 (`Qwen3-VL-8B`), local high-throughput **vLLM** OpenAI server, cloud APIs (`DashScope`/`GPT-4o`), and deterministic `MockVLMBackend` for CI—with unified per-tag call counts, latency, token usage, and peak VRAM telemetry.
3. **Fault-Tolerant Resumable Evaluation Pipeline**: Cross-platform lockfiles, SHA-256 config/code parity checks, atomic `.tmp -> .json` episode commits, and graceful cross-process IPC termination (`habitat_active_worker.py`).
4. **Closed-Loop Evaluation & Observability**: Official OpenEQA LLM-Match (`(sigma-1)/4`), efficiency-weighted score `S`, SPL, paired win/loss/tie comparisons, automated 3-way failure taxonomy (`never_saw / dropped / misread / stopped_too_early`), stratified human-audit CSV export, and interactive HTML/PNG trajectory replay dashboards.
5. **Extensible Boundary for Future Web Service**: Every episode artifact (`result.json`, `semantic_map_snapshot`, `evaluation.json`) is strictly schema-serialized so a FastAPI + WebSocket real-time control/replay backend can wrap `ActiveEQAAgent` and `runner.py` with zero core refactoring.

---

## 4. Quick Commands

```bash
# 1. Self-contained 5-condition demo + eval + PNG & interactive HTML replay (runs anywhere in <5s)
python scripts/run_active_eqa.py demo --output runs/demo-v2

# 2. Run all unit & end-to-end tests (preserves full compatibility with original 36 tests)
python -m unittest discover -s tests -v

# 3. Full Linux RTX 5090 workstation pipeline (dev calibration -> 59-question formal 5-condition -> ablation -> replays)
bash scripts/workstation_v2_run.sh
```
