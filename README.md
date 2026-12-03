Currently Completed:
Base model with abstract only, evaluated against lora on abstract only, lora performed better
Lora model trained on abstract + keywords outperformed lora on abstract only

## Headline Reranker (`reranker.py`, `generate_candidates.py`, `train_reranker.py`)

Generates multiple candidate headlines per article from the fine-tuned generator, checks the
oracle upper bound, and trains a cross-encoder reranker (`answerdotai/ModernBERT-base`) with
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
python train_reranker.py --target-metric hybrid
```
Saves the best validation checkpoint to `data/reranker/model/checkpoint` and writes a 4-way
comparison (Greedy vs. Random vs. Reranked vs. Oracle + headroom captured) to
`data/reranker/model/validation_metrics.json` and `validation_predictions.jsonl`.

To evaluate the saved reranker on the held-out test split (after generating test candidates):
```bash
python generate_candidates.py --splits test
python train_reranker.py --evaluate-only --eval-split test
```

### 3. Validation Findings (`lora_keywords` generator, $K=8$ candidates, `ModernBERT-base`)
- **Oracle headroom ($N=600$ validation, `7.83/8` mean unique candidates):** Greedy ROUGE-L `0.2277` vs. Oracle `0.3316` (`+0.1039` ROUGE-L, `+0.0761` BERTScore; oracle beats greedy on `79.5%` of articles).
- **Label supervision ($N=100$ validation selection split, 1,500 disjoint train articles):** `hybrid` (`0.5 * ROUGE-L + 0.5 * BERTScore`) outperformed pure `rougeL` supervision (`ROUGE-L 0.2400` vs. `0.2218`, `BERTScore 0.5278` vs. `0.5106`).
- **Unseen validation paired bootstrap ($N=500$ validation articles disjoint from the 100 selection rows, 10,000 resamples):**
  - Beats random sampled candidates by `+0.037` ROUGE-L / `+0.038` BERTScore (`0.1911 → 0.2285` ROUGE-L).
  - vs. Greedy: `ROUGE-1 0.2608 → 0.2645 (+0.0037, p=0.54)`, `ROUGE-2 0.0690 → 0.0718 (+0.0029, p=0.51)`, `ROUGE-L 0.2272 → 0.2285 (+0.0013, p=0.83)`, `BERTScore 0.5238 → 0.5274 (+0.0036, p=0.43)` — slight positive deltas across all metrics, within statistical noise.

### 4. Tests
```bash
python -m unittest discover -s tests -v
```
