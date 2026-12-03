Currently Completed:
Base model with abstract only, evaluated against lora on abstract only, lora performed better
Lora model trained on abstract + keywords outperformed lora on abstract only

## Headline Reranker (`reranker.py`, `generate_candidates.py`, `train_reranker.py`)

Generates multiple candidate headlines per article from the fine-tuned generator, checks the
oracle upper bound, and trains a cross-encoder reranker (`microsoft/deberta-v3-small`) with
ListNet (or pairwise margin) ranking loss to select the best candidate. For Google Colab GPU
execution, open `reranker_colab.ipynb` directly in Colab.

### 1. Generate candidates & run oracle check
Validation first for a quick diversity/headroom check (uses `data/lora_keywords/adapter` by default):
```bash
python generate_candidates.py --splits validation
```
Then generate disjoint training candidates (automatically excludes the 1,024 articles used to
fine-tune the LoRA adapter to prevent leakage):
```bash
python generate_candidates.py --splits validation train --train-size 1500
```
Outputs go to `data/reranker/`: `{split}_candidates.jsonl` (resumable), `{split}_scored.jsonl`,
and `{split}_oracle.json`. Pass `--use-wiki` to read `*_wiki.jsonl` and include `wiki_context`,
or `--target-metric hybrid` to label candidates with `0.5 * ROUGE-L + 0.5 * BERTScore`.

### 2. Train & evaluate the reranker
```bash
python train_reranker.py
```
Saves the best validation checkpoint to `data/reranker/model/checkpoint` and writes a 4-way
comparison (Greedy vs. Random vs. Reranked vs. Oracle + headroom captured) to
`data/reranker/model/validation_metrics.json` and `validation_predictions.jsonl`.

To evaluate the saved reranker on the held-out test split (after generating test candidates):
```bash
python generate_candidates.py --splits test
python train_reranker.py --evaluate-only --eval-split test
```

### 3. Tests
```bash
python -m unittest discover -s tests -v
```
