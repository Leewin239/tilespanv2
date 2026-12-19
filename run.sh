#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f env.local ]]; then source ./env.local; fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="$PWD/src${MEGATRON_ROOT:+:$MEGATRON_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export TILESCALE_PYTHON_PATH="${TILESCALE_PYTHON_PATH:-}"
export TILESCALE_ROOT="${TILESCALE_ROOT:-$PWD/../tilescale}"
python_bin=${PYTHON:-python}
tag=${TAG:-$(date +%Y%m%d-%H%M%S)}
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid TAG" >&2; exit 2; }
[[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^[^,]+,[^,]+$ ]] || {
  echo "Set CUDA_VISIBLE_DEVICES to the two H100s allocated to your job." >&2
  exit 2
}
mkdir -p logs
for model in ${MODELS:-qwen17}; do
  case "$model" in
    q06)    export QWEN_ROOT="${Q06_ROOT:?set Q06_ROOT}" ;;
    qwen17) export QWEN_ROOT="${QWEN17_ROOT:?set QWEN17_ROOT}" ;;
    q4)     export QWEN_ROOT="${Q4_ROOT:?set Q4_ROOT}" ;;
    qwen)   export QWEN_ROOT="${QWEN8_ROOT:?set QWEN8_ROOT}" ;;
    llama3) test -f "${LLAMA_CHECKPOINT:?set LLAMA_CHECKPOINT}" || { echo "Missing Llama checkpoint" >&2; exit 2; } ;;
    *) echo "Unknown model: $model" >&2; exit 2 ;;
  esac
  if [[ "$model" != llama3 && ! -f "$QWEN_ROOT/model.safetensors" && ! -f "$QWEN_ROOT/model.safetensors.index.json" ]]; then
    echo "Missing safetensors for $model" >&2; exit 2
  fi
  for mode in ${MODES:-auto}; do
    [[ "$mode" =~ ^[a-z]+$ ]] || exit 2
    if [[ "$mode" != native ]]; then
      test -f src/tilescale_threeops/native/_vmm_dlpack.so || { echo "Run scripts/build_native.py first" >&2; exit 2; }
      test -d "$TILESCALE_ROOT/examples/distributed" || { echo "Check TILESCALE_ROOT" >&2; exit 2; }
    fi
    log="logs/${tag}_${model}_$mode.log"
    (set -C; echo "GPUs $CUDA_VISIBLE_DEVICES" > "$log") || { echo "Use a new TAG" >&2; exit 2; }
    echo "Running $model $mode -> $log"
    timeout "${TIMEOUT:-600}" "$python_bin" -m torch.distributed.run --standalone --nproc-per-node=2 \
      bench.py "configs/$model.json" "$mode" "$@" >> "$log" 2>&1 || {
      tail -n 25 "$log" >&2
      exit 1
    }
    grep '^RESULT ' "$log" | cut -c1-100
  done
done
