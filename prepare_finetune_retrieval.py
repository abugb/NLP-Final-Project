"""Prepare a fresh matched retrieval run.

Install requirements.txt and the en_core_web_sm spaCy model first, then run:
    python prepare_finetune_retrieval.py --download-models
    sbatch run_finetune_retrieval.sbatch

After validation generation, submit run_finetune_score.sbatch validation.
After reviewing validation, submit run_finetune_test.sbatch, then
run_finetune_score.sbatch test once all test generation tasks finish.
Override Slurm account/partition/GPU options for your cluster as needed.
"""
import argparse
import subprocess
import sys

from retrieval_experiment import ROOT, prepare, select_rows
from finetune_retrieval import prepare_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-models", action="store_true")
    args = parser.parse_args()
    processed = ROOT / "data/processed"
    if any(not (processed / f"{split}.jsonl").exists()
           for split in ("train", "validation", "test")):
        subprocess.run([sys.executable, str(ROOT / "prepare_data.py")], check=True)
    validation = select_rows(ROOT / "data/lora_keywords/predictions.jsonl", 100)
    prepare(validation, ROOT / "data/retrieval_validation100")
    test = select_rows(processed / "test.jsonl", 0)
    prepare(test, ROOT / "data/retrieval_test_full")
    prepare_run()
    (ROOT / "logs").mkdir(exist_ok=True)
    if args.download_models:
        subprocess.run([sys.executable, str(ROOT / "download_assets.py")], check=True)
    print("Matched training inputs and evaluation snapshots are ready.")


if __name__ == "__main__":
    main()
