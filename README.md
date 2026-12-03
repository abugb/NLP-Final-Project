Currently Completed:
Base model with abstract only, evaluated against lora on abstract only, lora performed better
Lora model trained on abstract + keywords outperformed lora on abstract only

## Wikipedia fact retrieval (`wiki_retrieval.py`, `enrich_wiki.py`)

Adds short Wikipedia background on the people and places in each abstract, as a new
`wiki_context` column, e.g. `Background: Jafar Panahi: Jafar Panahi is an Iranian filmmaker and actor.`

**Setup** (needs internet): `pip install spacy && python -m spacy download en_core_web_sm`.
Set a User-Agent with contact info, or Wikipedia allows only ~10 requests/min (vs 200/min):
`WIKI_USER_AGENT="CS554-NYT-Headlines/0.1 (<repo URL or email>) python-requests"`.

**Run**: `python enrich_wiki.py` (validation, test, then train; or `--splits validation`).
Writes `data/processed/{split}_wiki.jsonl` (originals untouched) with `wiki_context` and
`wiki_entities`, plus `{split}_wiki_stats.json`, and prints coverage stats and 10 random
examples (`--stats-only` reprints them). It resumes if stopped; all lookups are cached in
`data/processed/wiki_cache.jsonl`, so later runs need no network. If the training machine has
no internet, run this elsewhere and copy the `*_wiki.jsonl` files over.

**Single abstract**: `from wiki_retrieval import get_context; get_context(abstract, keywords)`.
Keywords are optional but recommended: NYT keywords like `"Panahi, Jafar"` fix misspelled
or surname-only names in the abstract.

**How it works**: spaCy NER keeps PERSON, GPE, LOC, ORG and NORP, at most 3 per article, people first. Each
name is looked up on Wikipedia, 20 per request. Disambiguation pages, missing pages, unresolvable
surnames and person redirects to a different surname are skipped (precision over recall).
Each entity gets 1-2 sentences, at most ~28 words; the whole string stays under ~85 words (~110 tokens).

**Ablation switch**: an empty `wiki_context` means "no retrieval", so in a prompt builder:
`background = f"\n{article['wiki_context']}" if USE_WIKI and article.get("wiki_context") else ""`.

**Limitation**: Wikipedia reflects today, not the article's date (2008-2021). For example, a
2009 article about a sitting politician gets a summary that may describe later events
or a later office. Entity linking also depends on exact Wikipedia titles, so recall is limited.

### Wiki LoRA (`finetune_wiki.py`, `wiki_colab.ipynb`)

`python enrich_wiki.py --splits train validation test --train-sample 1024` enriches only the
1,024 training articles the LoRA uses (coverage: 76% train subset, 78% validation and test).
`python finetune_wiki.py` (GPU; on Colab use `wiki_colab.ipynb`) trains a keywords + Wikipedia
background adapter with the same articles, rank, learning rate and seed as `lora_keywords` and
compares both on the same 100 validation articles. Results are in `data/lora_wiki/`.

**Result: retrieval does not help.** Overall ROUGE-L is 0.2319 (keywords) vs. 0.2377 (wiki),
but the paired bootstrap 95% CI for the difference is [-0.007, +0.020]. The whole gain comes
from the 32 articles that got *no* background, whose prompts are identical for both adapters, so it is
training noise. On the 68 articles that did get background, ROUGE-L is 0.2215 vs. 0.2206 and
ROUGE-2 drops from 0.079 to 0.072. Only 7 of those 68 outputs use a word found only in the background, and several of
them are hallucinations the background made possible, e.g. "Mehdi Ben Barka, the Moroccan
Revolutionary, Dies at 82" for a story about an investigation ending.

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
