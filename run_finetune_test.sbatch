#!/bin/bash
#SBATCH --job-name=nyt-wiki-ft-test
#SBATCH --account=cs551
#SBATCH --partition=academic
#SBATCH --qos=short
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-5%2
#SBATCH --output=logs/finetune-test-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
systems=(control wiki keywords_original)
condition=${systems[$((SLURM_ARRAY_TASK_ID / 2))]}
shard=$((SLURM_ARRAY_TASK_ID % 2))
.venv/bin/python -u finetune_retrieval.py generate --system "$condition" --split test --shard "$shard" --shards 2
