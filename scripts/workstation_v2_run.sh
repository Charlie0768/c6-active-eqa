#!/usr/bin/env bash
# Turnkey Linux + RTX 5090 (24 GB) workstation pipeline for C6 Active EQA v2.
# Runs:
#   1. Dev-set 12-question 5-condition benchmark (B0, B1_random, B1_frontier, B2_guided, B3_semantic_map)
#   2. Conformal stopping-threshold calibration on dev split
#   3. Frozen 59-question HM3D formal 5-condition comparison with calibrated tau*
#   4. Ablation: B3_semantic_map with early stopping disabled (--no-early-stop)
#   5. OpenEQA LLM-Match evaluation + 3-way failure taxonomy + top-down & first-person HTML/PNG replays
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-models/workstation-qwen3-vl-8b}"
HABITAT_PY="${HABITAT_PY:-runs/habitat-env/bin/python}"
BACKEND="${BACKEND:-cuda}"          # Switch to 'vllm' if serving via vLLM OpenAI server on :8000
API_BASE="${API_BASE:-http://127.0.0.1:8000/v1}"
JUDGE_BACKEND="${JUDGE_BACKEND:-none}" # Set to 'vllm' or 'openai' for full LLM-Match judge
JUDGE_MODEL="${JUDGE_MODEL:-$MODEL_DIR}"
OUT_ROOT="${OUT_ROOT:-runs/v2-formal-$(date +%Y%m%d)}"

mkdir -p "$OUT_ROOT"
echo "=== [0/5] Running unit test suite ==="
python -m unittest discover -s tests -v

echo "=== [1/5] Development split (12 questions x 5 conditions) ==="
python -u scripts/run_active_eqa.py run \
  --split development \
  --run "$OUT_ROOT/dev-5cond" \
  --backend "$BACKEND" \
  --model "$MODEL_DIR" \
  --api-base "$API_BASE" \
  --habitat-python "$HABITAT_PY" \
  --max-frames 4 \
  --confidence-threshold 0.80

python -u scripts/run_active_eqa.py evaluate \
  --run "$OUT_ROOT/dev-5cond" \
  --judge-backend "$JUDGE_BACKEND" \
  --judge-model "$JUDGE_MODEL" \
  --judge-api-base "$API_BASE"

echo "=== [2/5] Calibrating conformal early-stopping threshold tau* on dev split ==="
python -u scripts/run_active_eqa.py calibrate \
  --eval-json "$OUT_ROOT/dev-5cond/eval/evaluation.json" \
  --condition B3_semantic_map \
  --alpha 0.15 \
  --output "$OUT_ROOT/calibrated_tau.json"

TAU=$(python -c "import json; print(json.load(open('$OUT_ROOT/calibrated_tau.json'))['calibrated_threshold'])")
echo "Using calibrated threshold tau* = $TAU"

echo "=== [3/5] Frozen 59-question HM3D formal 5-condition benchmark ==="
python -u scripts/run_active_eqa.py run \
  --split test \
  --run "$OUT_ROOT/test59-5cond" \
  --backend "$BACKEND" \
  --model "$MODEL_DIR" \
  --api-base "$API_BASE" \
  --habitat-python "$HABITAT_PY" \
  --max-frames 4 \
  --confidence-threshold "$TAU"

echo "=== [4/5] Ablation: B3_semantic_map full 20-action budget (--no-early-stop) ==="
python -u scripts/run_active_eqa.py run \
  --split test \
  --run "$OUT_ROOT/test59-ablation-no-stop" \
  --backend "$BACKEND" \
  --model "$MODEL_DIR" \
  --api-base "$API_BASE" \
  --habitat-python "$HABITAT_PY" \
  --conditions B3_semantic_map \
  --max-frames 4 \
  --no-early-stop

echo "=== [5/5] Final OpenEQA LLM-Match Evaluation & Top-Down + First-Person Replays ==="
python -u scripts/run_active_eqa.py evaluate \
  --run "$OUT_ROOT/test59-5cond" \
  --judge-backend "$JUDGE_BACKEND" \
  --judge-model "$JUDGE_MODEL" \
  --judge-api-base "$API_BASE" \
  --audit-sample 30

python -u scripts/run_active_eqa.py replay \
  --run "$OUT_ROOT/test59-5cond" \
  --max-questions 16

echo "DONE. Reports & interactive replay dashboard ready under: $OUT_ROOT/test59-5cond/"
