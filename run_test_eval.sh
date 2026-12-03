#!/bin/bash
# Final test-set evaluation outside Colab (same steps as test_colab.ipynb).
#
#   bash run_test_eval.sh prefetch   # on a node with internet: download the splits and models
#   sbatch run_test_eval.sh          # or: bash run_test_eval.sh, on a GPU node
#
# TEST_SIZE=2000 runs a seeded test subset instead of all 5,301 articles.
# The reranker rows need its checkpoint at data/reranker/model/checkpoint/ (model.safetensors etc.);
# without it the four generator rows are still produced.
#
#SBATCH --job-name=headline-test-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=test_eval_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

SIZE_FLAG=${TEST_SIZE:+--test-size $TEST_SIZE}

if [ "${1:-}" = "prefetch" ]; then
    python make_splits.py
    python -c "
from huggingface_hub import snapshot_download
from baseline import MODEL, REVISION
snapshot_download(MODEL, revision=REVISION)
snapshot_download('sentence-transformers/all-MiniLM-L6-v2')
print('Models cached.')
"
    exit 0
fi

nvidia-smi
python make_splits.py

# Step 2: base, LoRA abstract, LoRA + keywords, LoRA + keywords + wiki (resumable)
python evaluate_test.py --batch-size 32 $SIZE_FLAG

# Step 3: reranker on the keywords LoRA's candidates
if [ -f data/reranker/model/checkpoint/model.safetensors ]; then
    # 8 candidates per article, so the candidate batch holds 8x as many sequences; halve it below 40 GB
    CANDIDATE_BATCH=$(python -c "import torch; print(32 if torch.cuda.get_device_properties(0).total_memory >= 40e9 else 16)")
    python generate_candidates.py --splits test --target-metric hybrid --batch-size "$CANDIDATE_BATCH" $SIZE_FLAG
    python train_reranker.py --evaluate-only --eval-split test
    # Step 4: final table with the reranker rows (rescoring only)
    python evaluate_test.py $SIZE_FLAG
else
    echo "No reranker checkpoint at data/reranker/model/checkpoint; skipping the reranker rows."
fi

echo "Done. Results: data/test_eval/results.md and data/test_eval/metrics.json"
