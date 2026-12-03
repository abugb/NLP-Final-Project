#!/bin/bash
#SBATCH --job-name=nyt-wiki-ft-score
#SBATCH --account=bnephew
#SBATCH --partition=short
#SBATCH --qos=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/finetune-score-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
.venv/bin/python -u finetune_retrieval.py score --split "${1:-validation}"
