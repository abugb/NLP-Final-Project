# NYT Headline Generation

Qwen3.5-2B LoRA: 1,024 training examples, 256 updates. Evaluation: 5,301 test articles. Scores x100.

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | MiniLM BERTScore |
|---|---:|---:|---:|---:|
| Existing keywords LoRA | 27.59 | 8.67 | 24.37 | 52.82 |
| Matched no-retrieval LoRA | 27.55 | 8.45 | 24.23 | 52.75 |
| Wikipedia LoRA | 27.64 | 8.90 | 24.46 | 52.79 |

Wikipedia vs. existing keywords: ROUGE-L +0.09 (95% CI [-0.18, +0.35]); no clear overall improvement.
Single training seed; current Wikipedia snapshot; reused test benchmark.

[Results](results/retrieval_finetune/test/RESULTS.md) | [Metrics](results/retrieval_finetune/test/metrics.json) | [Wiki adapter](models/wiki_lora)
