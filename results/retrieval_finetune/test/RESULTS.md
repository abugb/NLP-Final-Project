# Matched Wikipedia LoRA evaluation: test

5301 examples; Wikipedia coverage 78.19%. Scores multiplied by 100.

Both new adapters start from the pinned base model: 1,024 examples, one epoch,
256 AdamW updates, seed 50, rank 8, alpha 16, learning rate 2e-4, q_proj/v_proj.
The original keywords adapter is the saved main-branch baseline.

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | MiniLM BERTScore-F1 | Exact match |
|---|---:|---:|---:|---:|---:|
| keywords_original | 27.59 | 8.67 | 24.37 | 52.82 | 1.34 |
| control | 27.55 | 8.45 | 24.23 | 52.75 | 1.32 |
| wiki | 27.64 | 8.90 | 24.46 | 52.79 | 1.36 |

## wiki_minus_control

Paired abstract-group bootstrap, 20,000 draws, unadjusted 95% intervals.

| Metric | Difference (points) | 95% interval |
|---|---:|---:|
| rouge1 | +0.09 | [-0.24, 0.46] |
| rouge2 | +0.45 | [-0.03, 1.25] |
| rougeL | +0.23 | [-0.08, 0.58] |

## wiki_minus_keywords_original

Paired abstract-group bootstrap, 20,000 draws, unadjusted 95% intervals.

| Metric | Difference (points) | 95% interval |
|---|---:|---:|
| rouge1 | +0.05 | [-0.24, 0.34] |
| rouge2 | +0.23 | [0.02, 0.44] |
| rougeL | +0.09 | [-0.18, 0.35] |

## Interpretation and limitations

The ROUGE-L interval includes zero; this run does not establish an improvement.
Source, adapter and input hashes, prediction alignment, ROUGE reproduction, and split-overlap checks passed.
Only one training seed was run; intervals do not measure training variability.
ROUGE/BERTScore measure similarity to the NYT reference, not verified factual correctness.
Wikipedia is a current snapshot and may contain facts newer than the historical articles.
Evaluate the fixed configuration after validation; test was previously inspected for inference-only retrieval, so this is a reused benchmark, not a fresh blind holdout.
