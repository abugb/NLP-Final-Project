# Matched Wikipedia LoRA evaluation: validation

100 examples; Wikipedia coverage 68.00%. Scores multiplied by 100.

Both new adapters start from the pinned base model: 1,024 examples, one epoch,
256 AdamW updates, seed 50, rank 8, alpha 16, learning rate 2e-4, q_proj/v_proj.
The original keywords adapter is the saved main-branch baseline.

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | MiniLM BERTScore-F1 | Exact match |
|---|---:|---:|---:|---:|---:|
| keywords_original | 26.45 | 8.81 | 23.15 | 51.71 | 2.00 |
| control | 26.54 | 8.47 | 22.88 | 51.08 | 2.00 |
| wiki | 25.90 | 8.74 | 22.89 | 51.75 | 2.00 |

## wiki_minus_control

Paired abstract-group bootstrap, 20,000 draws, unadjusted 95% intervals.

| Metric | Difference (points) | 95% interval |
|---|---:|---:|
| rouge1 | -0.64 | [-1.93, 0.68] |
| rouge2 | +0.27 | [-0.37, 0.96] |
| rougeL | +0.01 | [-1.18, 1.22] |

## wiki_minus_keywords_original

Paired abstract-group bootstrap, 20,000 draws, unadjusted 95% intervals.

| Metric | Difference (points) | 95% interval |
|---|---:|---:|
| rouge1 | -0.54 | [-2.18, 1.11] |
| rouge2 | -0.07 | [-0.89, 0.71] |
| rougeL | -0.26 | [-1.70, 1.17] |

## Interpretation and limitations

The ROUGE-L interval includes zero; this run does not establish an improvement.
Source, adapter and input hashes, prediction alignment, ROUGE reproduction, and split-overlap checks passed.
Only one training seed was run; intervals do not measure training variability.
ROUGE/BERTScore measure similarity to the NYT reference, not verified factual correctness.
Wikipedia is a current snapshot and may contain facts newer than the historical articles.
Evaluate the fixed configuration after validation; test was previously inspected for inference-only retrieval, so this is a reused benchmark, not a fresh blind holdout.

## Qualitative checks on validation

Two examples selected by the largest ROUGE-L changes illustrate why overlap scores do not establish factual correctness:

- In the Ben Barka example, the abstract says an investigation ended in 1966. The wiki model generates “Mehdi Ben Barka, a Moroccan Revolutionary, Dies at 82”, adding a death and age unsupported by any supplied input, while ROUGE-L increases.
- In the Gaza video example, the control headline attributes the shooting to Israeli police without that attribution in the abstract. The wiki headline avoids that unsupported attribution, while ROUGE-L decreases.

These are illustrative observations, not an estimated factuality error rate. Full inputs, predictions, and selection details are in `diagnostics.json`.
