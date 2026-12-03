#!/bin/bash
#SBATCH --job-name=nyt-wiki-finetune
#SBATCH --account=cs551
#SBATCH --partition=academic
#SBATCH --qos=short
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/finetune-retrieval-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
systems=(control wiki)
condition=${systems[$SLURM_ARRAY_TASK_ID]}
.venv/bin/python -u finetune_retrieval.py train --system "$condition"
.venv/bin/python -u finetune_retrieval.py generate --system "$condition" --split validation
if [ "$condition" = control ]; then
    .venv/bin/python -u finetune_retrieval.py generate --system keywords_original --split validation
fi
