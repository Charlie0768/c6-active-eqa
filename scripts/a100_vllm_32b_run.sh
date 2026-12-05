#!/usr/bin/env bash
# Turnkey single-GPU A100/A800 (80 GB) or H20/H100 (80-96 GB) vLLM + Qwen3-VL-32B-Instruct pipeline
# for C6 Active EQA v2.1 (strictly 1 GPU, 20-action budget, same model across all 5 conditions).
#
# Features:
#   - Full 960x540 RGB input via local vLLM OpenAI server (eliminates 5090 Conv3d bottleneck)
#   - BBox target-presence gating + high-res Crop & Zoom verification
#   - B3 Visual Frontier Selection + 2D RGB-only Semantic Occupancy Map & A* planner
#   - Unified 6-frame final batch reranking across B1/B2/B3
#   - Multi-seed B1_random (3 seeds: 17 42 99) for mean +/- std reporting (Playbook requirement)
#   - Core ablations (--no-early-stop and --no-crop-zoom) + independent LLM-Match evaluation + HTML/PNG replays
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-models/Qwen3-VL-32B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-VL-32B-Instruct}"
HABITAT_PY="${HABITAT_PY:-runs/habitat-env/bin/python}"
VLLM_PORT="${VLLM_PORT:-8000}"
API_BASE="${API_BASE:-http://127.0.0.1:${VLLM_PORT}/v1}"
START_VLLM="${START_VLLM:-1}"           # Set 0 if you already launched vLLM in another tmux window
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
MAX_FRAMES="${MAX_FRAMES:-6}"
RANDOM_SEEDS="${RANDOM_SEEDS:-17 42 99}"
ALLOW_PITCH="${ALLOW_PITCH:-0}"         # Set 1 to enable LookUp/LookDown across all conditions

# Independent judge for official OpenEQA LLM-Match (Playbook: use a different model from the tested agent!)
# Example:
#   JUDGE_BACKEND=openai JUDGE_MODEL=qwen-max JUDGE_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1 JUDGE_API_KEY=sk-...
JUDGE_BACKEND="${JUDGE_BACKEND:-none}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4o-mini}"
JUDGE_API_BASE="${JUDGE_API_BASE:-}"
JUDGE_API_KEY="${JUDGE_API_KEY:-}"

OUT_ROOT="${OUT_ROOT:-runs/v21-qwen3vl32b-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT_ROOT"

VLLM_PID=""
cleanup() {
  if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "Stopping local vLLM server (pid=$VLLM_PID)..."
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

PITCH_ARGS=()
if [[ "$ALLOW_PITCH" == "1" ]]; then
  PITCH_ARGS+=(--allow-pitch)
fi

JUDGE_ARGS=(--judge-backend "$JUDGE_BACKEND" --judge-model "$JUDGE_MODEL")
if [[ -n "$JUDGE_API_BASE" ]]; then
  JUDGE_ARGS+=(--judge-api-base "$JUDGE_API_BASE")
fi
if [[ -n "$JUDGE_API_KEY" ]]; then
  JUDGE_ARGS+=(--judge-api-key "$JUDGE_API_KEY")
fi

# Record reproducibility metadata
{
  echo "timestamp=$(date -Is)"
  echo "model_path=$MODEL_PATH"
  echo "served_model_name=$SERVED_MODEL_NAME"
  echo "max_frames=$MAX_FRAMES"
  echo "random_seeds=$RANDOM_SEEDS"
  echo "allow_pitch=$ALLOW_PITCH"
  echo "judge_backend=$JUDGE_BACKEND"
  echo "judge_model=$JUDGE_MODEL"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
} > "$OUT_ROOT/environment_summary.txt"

echo "=== [0/6] Unit tests & Habitat EGL smoke check ==="
python -m unittest tests/test_active_eqa_v2.py -v
"$HABITAT_PY" scripts/habitat_smoke.py \
  --scene data/raw/route-a/example/GLAQ4DNUx5U.basis.glb \
  --output "$OUT_ROOT/egl-smoke"

if [[ "$START_VLLM" == "1" ]]; then
  echo "=== Launching single-GPU vLLM server for $MODEL_PATH on :$VLLM_PORT ==="
  vllm serve "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --host 127.0.0.1 \
    --port "$VLLM_PORT" \
    --dtype bfloat16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --enable-prefix-caching \
    --limit-mm-per-prompt '{"image": 8}' \
    --trust-remote-code \
    > "$OUT_ROOT/vllm_server.log" 2>&1 &
  VLLM_PID=$!

  echo "Waiting for vLLM server health check..."
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
      echo "vLLM server is READY!"
      break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "ERROR: vLLM server exited prematurely. Check $OUT_ROOT/vllm_server.log" >&2
      tail -n 50 "$OUT_ROOT/vllm_server.log" >&2 || true
      exit 1
    fi
    sleep 2
  done
fi

echo "=== [1/6] Development split (12 questions x 5 conditions, 3 seeds for B1_random) ==="
# shellcheck disable=SC2086
python -u scripts/run_active_eqa.py run \
  --split development \
  --run "$OUT_ROOT/dev-5cond" \
  --backend vllm \
  --model "$SERVED_MODEL_NAME" \
  --api-base "$API_BASE" \
  --habitat-python "$HABITAT_PY" \
  --budget 20 \
  --max-frames "$MAX_FRAMES" \
  --random-seeds $RANDOM_SEEDS \
  --confidence-threshold 0.80 \
  "${PITCH_ARGS[@]}"

echo "=== [2/6] Evaluating dev split & calibrating early-stopping threshold tau* ==="
python -u scripts/run_active_eqa.py evaluate \
  --run "$OUT_ROOT/dev-5cond" \
  "${JUDGE_ARGS[@]}" \
  --audit-sample 12

python -u scripts/run_active_eqa.py calibrate \
  --eval-json "$OUT_ROOT/dev-5cond/eval/evaluation.json" \
  --condition B3_semantic_map \
  --alpha 0.15 \
  --budget 20 \
  --output "$OUT_ROOT/calibrated_tau.json"

TAU=$(python -c "import json; print(json.load(open('$OUT_ROOT/calibrated_tau.json'))['calibrated_threshold'])")
echo "Frozen calibrated threshold from dev split: tau* = $TAU"

echo "=== [3/6] Frozen 59-question HM3D formal 5-condition benchmark ==="
# shellcheck disable=SC2086
python -u scripts/run_active_eqa.py run \
  --split test \
  --run "$OUT_ROOT/test59-5cond" \
  --backend vllm \
  --model "$SERVED_MODEL_NAME" \
  --api-base "$API_BASE" \
  --habitat-python "$HABITAT_PY" \
  --budget 20 \
  --max-frames "$MAX_FRAMES" \
  --random-seeds $RANDOM_SEEDS \
  --confidence-threshold "$TAU" \
  "${PITCH_ARGS[@]}"

echo "=== [4/6] Ablation A: B3_semantic_map full 20-action budget (--no-early-stop) ==="
python -u scripts/run_active_eqa.py run \
  --split test \
  --run "$OUT_ROOT/test59-ablation-no-stop" \
  --backend vllm \
  --model "$SERVED_MODEL_NAME" \
  --api-base "$API_BASE" \
  --habitat-python "$HABITAT_PY" \
  --conditions B3_semantic_map \
  --budget 20 \
  --max-frames "$MAX_FRAMES" \
  --no-early-stop \
  "${PITCH_ARGS[@]}"

echo "=== [5/6] Ablation B: B3_semantic_map without Crop & Zoom (--no-crop-zoom) ==="
python -u scripts/run_active_eqa.py run \
  --split test \
  --run "$OUT_ROOT/test59-ablation-no-zoom" \
  --backend vllm \
  --model "$SERVED_MODEL_NAME" \
  --api-base "$API_BASE" \
  --habitat-python "$HABITAT_PY" \
  --conditions B3_semantic_map \
  --budget 20 \
  --max-frames "$MAX_FRAMES" \
  --confidence-threshold "$TAU" \
  --no-crop-zoom \
  "${PITCH_ARGS[@]}"

echo "=== [6/6] Final OpenEQA LLM-Match Evaluation & Top-Down + First-Person Replays ==="
for subrun in test59-5cond test59-ablation-no-stop test59-ablation-no-zoom; do
  python -u scripts/run_active_eqa.py evaluate \
    --run "$OUT_ROOT/$subrun" \
    "${JUDGE_ARGS[@]}" \
    --audit-sample 30
done

python -u scripts/run_active_eqa.py replay \
  --run "$OUT_ROOT/test59-5cond" \
  --max-questions 20

echo "=== ALL DONE ==="
echo "Main Markdown report: $OUT_ROOT/test59-5cond/eval/evaluation_report.md"
echo "Human audit sample:   $OUT_ROOT/test59-5cond/eval/human_audit_sample.csv"
echo "Interactive replays:  $OUT_ROOT/test59-5cond/replays/replay_dashboard.html"
