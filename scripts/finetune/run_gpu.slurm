#!/bin/bash
# Run one KamiKnows command on a GPU node (no Ollama: models loaded by the command).
#
# Usage (from the repository root, with the environment that has the command's libraries):
#   PYTHON=python sbatch --job-name=KK-ppl scripts/finetune/run_gpu.slurm scripts/finetune/perplexity.py ... --output-dir outputs/<run>
#
#SBATCH --job-name=KK
#SBATCH --account=kamiknows
#SBATCH --qos=kamiknows
#SBATCH --partition=bare-metal-GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

PYTHON="${PYTHON:-python}"
LOG_DIR="${KK_LOG_DIR:-outputs/_slurm_logs}"
GPU_LOG="$LOG_DIR/gpu-${SLURM_JOB_ID:-local}.csv"
COMMAND_LOG="$LOG_DIR/${SLURM_JOB_NAME:-KK}-${SLURM_JOB_ID:-local}.log"
[ $# -gt 0 ] || { echo "usage: sbatch scripts/finetune/run_gpu.slurm <script.py> [args...]" >&2; exit 2; }

OUTPUT_DIR=""
previous=""
for arg in "$@"; do
  [ "$previous" = "--output-dir" ] && OUTPUT_DIR="$arg"
  previous="$arg"
done

mkdir -p "$LOG_DIR"
exec > >(tee -a "$COMMAND_LOG") 2>&1
GPU_LOGGER_PID=""
if command -v nvidia-smi > /dev/null; then
  nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
             --format=csv,nounits -l 1 > "$GPU_LOG" 2>&1 &
  GPU_LOGGER_PID=$!
fi
finish() {
  [ -n "$GPU_LOGGER_PID" ] && kill "$GPU_LOGGER_PID" 2>/dev/null || true
  if [ -n "$OUTPUT_DIR" ] && [ -d "$OUTPUT_DIR" ]; then
    cp "$GPU_LOG" "$OUTPUT_DIR/gpu.csv" 2>/dev/null || true
    cp "$COMMAND_LOG" "$OUTPUT_DIR/slurm.log" 2>/dev/null || true
  fi
}
trap finish EXIT

echo "Command started $(date -Iseconds)"
"$PYTHON" -u "$@"
echo "Command finished $(date -Iseconds)"
