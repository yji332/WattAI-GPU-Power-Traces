#!/usr/bin/env bash
# PACE single-GPU example. Replace YOUR_ACCOUNT and YOUR_EMAIL before submitting.
# Submit from the repository root after creating Code/results/output and error.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=inferno
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=A100-40GB
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --job-name=WattAI_example
#SBATCH --output=Code/results/output/example_%j_output.txt
#SBATCH --error=Code/results/error/example_%j_error.txt
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=BEGIN,END,FAIL
set -euo pipefail

# SLURM_SUBMIT_DIR is used because Slurm executes a spooled copy of this file.
CODE_ROOT="${WATTAI_CODE_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}/Code}"
export GPU_PROFILE_ROOT="${GPU_PROFILE_ROOT:-$CODE_ROOT}"
export GPU_PROFILE_PYTHON="${GPU_PROFILE_PYTHON:-python3}"
if type module >/dev/null 2>&1; then
  if [[ -n "${GPU_PROFILE_COMPILER_MODULE:-}" ]]; then module load "$GPU_PROFILE_COMPILER_MODULE"; fi
  if [[ -n "${GPU_PROFILE_MPI_MODULE:-}" ]]; then module load "$GPU_PROFILE_MPI_MODULE"; fi
  module load "${GPU_PROFILE_CUDA_MODULE:-cuda}"
fi
cd -- "$CODE_ROOT"

# These flags override the workload's top-of-file CONFIG; edit them for a new run.
# The controller calls build_power.sh automatically before launching the sampler.
bash scripts/run_workload.sh --workload train_imagenet100.py -- \
  --experiment-id demo_imagenet \
  --batch-size 32 --precision fp32 \
  --stop-rule epochs --epochs 1
