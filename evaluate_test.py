"""Final ablation on the test split: every system on the same test articles.

    python evaluate_test.py                  # all 5,301 test articles
    python evaluate_test.py --test-size 500  # quick run on a seeded subset

Generates greedy headlines for the base model and the three LoRA adapters (resumable, one
file per system in data/test_eval/), then scores them. If the reranker has been evaluated on
the same test articles (generate_candidates.py --splits test, then train_reranker.py
--evaluate-only --eval-split test), its picks are added as the last row. Each row is compared
with the row before it by a paired bootstrap, and the copy check reports how often a system
reproduces the real NYT headline.
"""

import argparse
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
from bert_score import score as bert_score
from dotenv import load_dotenv
from peft import PeftModel
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import SEED, headline_prompt, load_checkpoint
from finetune import load_split
from finetune_context import context_prompt
from finetune_wiki import attach_wiki, wiki_prompt

# (name, adapter directory or None for the base model, prompt builder), in ablation order.
SYSTEMS = [
    ("base", None, lambda article: headline_prompt(article["abstract"])),
    ("lora_abstract", "lora_pilot", lambda article: headline_prompt(article["abstract"])),
    ("lora_keywords", "lora_keywords", context_prompt),
    ("lora_wiki", "lora_wiki", wiki_prompt),
]
BOOTSTRAP_SAMPLES = 10_000


@torch.inference_mode()
def generate_batch(prompts, tokenizer, model, max_new_tokens=64):
    """Batched version of baseline.generate_from_prompt (greedy, left padding)."""
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        )
        for prompt in prompts
    ]
    inputs = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id
    )
    headlines = output[:, inputs["input_ids"].shape[-1]:]
    return [text.strip() for text in tokenizer.batch_decode(headlines, skip_special_tokens=True)]


def generate_system(name, prompt_for_article, articles, tokenizer, model, path, batch_size):
    done = load_split(path) if path.is_file() else []
    if [row["id"] for row in done] != [article["id"] for article in articles[:len(done)]]:
        raise SystemExit(f"{path} does not match the current test sample; delete it and rerun.")
    if len(done) == len(articles):
        print(f"{name}: already generated")
        return
    with path.open("a", encoding="utf-8", buffering=1) as output:
        for start in range(len(done), len(articles), batch_size):
            batch = articles[start:start + batch_size]
            predictions = generate_batch([prompt_for_article(article) for article in batch], tokenizer, model)
            for article, prediction in zip(batch, predictions):
                row = {"id": article["id"], "reference": article["headline"], "prediction": prediction}
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{name}: {start + len(batch)}/{len(articles)}")


def normalize(text):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", text.casefold().replace("’", "'"))).strip()


def per_article_scores(references, predictions, bert_device):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge = [scorer.score(reference, prediction) for reference, prediction in zip(references, predictions)]
    _, _, bert_f1 = bert_score(
        predictions,
        references,
        model_type="sentence-transformers/all-MiniLM-L6-v2",
        num_layers=6,
        device=bert_device,
    )
    return {
        "rouge1": np.array([row["rouge1"].fmeasure for row in rouge]),
        "rouge2": np.array([row["rouge2"].fmeasure for row in rouge]),
        "rougeL": np.array([row["rougeL"].fmeasure for row in rouge]),
        "bertscore_f1": bert_f1.numpy().astype(float),
        "exact_match": np.array([reference == prediction for reference, prediction in zip(references, predictions)], float),
        "normalized_match": np.array(
            [normalize(reference) == normalize(prediction) for reference, prediction in zip(references, predictions)], float
        ),
        "prediction_words": np.array([len(prediction.split()) for prediction in predictions], float),
    }


def summarize(scores):
    summary = {key: float(values.mean()) for key, values in scores.items() if key != "prediction_words"}
    summary["median_prediction_words"] = float(np.median(scores["prediction_words"]))
    return summary


def paired_bootstrap(new, old, seed=SEED):
    """Mean difference new - old with a 95% CI and two-sided p-value over resampled articles."""
    differences = new - old
    rng = np.random.default_rng(seed)
    means = np.concatenate([
        differences[rng.integers(0, len(differences), (1000, len(differences)))].mean(axis=1)
        for _ in range(BOOTSTRAP_SAMPLES // 1000)
    ])
    p_value = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return {
        "delta": float(differences.mean()),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "p_value": float(p_value),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-size", type=int, help="Seeded test subset (default: the whole test split).")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    project_dir = Path(__file__).resolve().parent
    load_dotenv(project_dir / ".env")
    data_dir = project_dir / "data"
    processed_dir = data_dir / "processed"
    output_dir = data_dir / "test_eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Same selection as generate_candidates.py --splits test [--test-size N], so the reranker row matches.
    articles = load_split(processed_dir / "test.jsonl")
    if args.test_size and args.test_size < len(articles):
        articles = random.Random(SEED).sample(articles, args.test_size)
    articles = attach_wiki(articles, processed_dir / "test_wiki.jsonl")
    ids = [article["id"] for article in articles]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pending = [
        system for system in SYSTEMS
        if not (output_dir / f"{system[0]}_predictions.jsonl").is_file()
        or len(load_split(output_dir / f"{system[0]}_predictions.jsonl")) < len(articles)
    ]
    if pending:
        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        token = os.getenv("HF_TOKEN")
        tokenizer = load_checkpoint(AutoTokenizer, token)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = load_checkpoint(AutoModelForCausalLM, token, dtype=dtype).to(device)
        adapters = [system for system in SYSTEMS if system[1]]
        model = PeftModel.from_pretrained(base, data_dir / adapters[0][1] / "adapter", adapter_name=adapters[0][0])
        for name, folder, _ in adapters[1:]:
            model.load_adapter(data_dir / folder / "adapter", adapter_name=name)
        model.eval()
        for name, folder, prompt_for_article in pending:
            path = output_dir / f"{name}_predictions.jsonl"
            if folder:
                model.set_adapter(name)
                generate_system(name, prompt_for_article, articles, tokenizer, model, path, args.batch_size)
            else:
                with model.disable_adapter():
                    generate_system(name, prompt_for_article, articles, tokenizer, model, path, args.batch_size)
        del model, base
        if device == "cuda":
            torch.cuda.empty_cache()

    predictions = {name: load_split(output_dir / f"{name}_predictions.jsonl") for name, _, _ in SYSTEMS}
    comparisons = [(new, old) for (old, _, _), (new, _, _) in zip(SYSTEMS, SYSTEMS[1:])]
    reranker_path = data_dir / "reranker" / "model" / "test_predictions.jsonl"
    if reranker_path.is_file():
        reranker_rows = {row["id"]: row for row in load_split(reranker_path)}
        if set(reranker_rows) != set(ids):
            raise SystemExit(f"{reranker_path} covers different test articles; rerun the reranker with the same --test-size.")
        ordered = [reranker_rows[article_id] for article_id in ids]
        # The candidate pool's own greedy pick is the fair baseline for the reranker.
        predictions["lora_keywords_sampled_greedy"] = [
            {"id": row["id"], "reference": row["reference"], "prediction": row["greedy"]} for row in ordered
        ]
        predictions["lora_keywords_reranked"] = [
            {"id": row["id"], "reference": row["reference"], "prediction": row["reranked"]} for row in ordered
        ]
        comparisons.append(("lora_keywords_reranked", "lora_keywords_sampled_greedy"))
    else:
        print(f"No reranker test predictions at {reranker_path}; reporting the four generator rows only.")

    references = [article["headline"] for article in articles]
    scores = {}
    for name, rows in predictions.items():
        if [row["id"] for row in rows] != ids:
            raise SystemExit(f"{name} predictions do not match the test sample order.")
        print(f"Scoring {name}...")
        scores[name] = per_article_scores(references, [row["prediction"] for row in rows], device)

    report = {
        "test_articles": len(articles),
        "test_articles_with_background": sum(bool(article["wiki_context"]) for article in articles),
        "seed": SEED,
        "median_reference_words": float(np.median([len(reference.split()) for reference in references])),
        "systems": {name: summarize(system_scores) for name, system_scores in scores.items()},
        "comparisons": {
            f"{new} vs {old}": {
                metric: paired_bootstrap(scores[new][metric], scores[old][metric])
                for metric in ("rouge1", "rouge2", "rougeL", "bertscore_f1")
            }
            for new, old in comparisons
        },
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"Test split: {report['test_articles']} articles "
        f"({report['test_articles_with_background']} with Wikipedia background), "
        f"median reference length {report['median_reference_words']:g} words.",
        "",
        "| System | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore | Exact copy | Normalized copy | Median words |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, summary in report["systems"].items():
        lines.append(
            f"| {name} | {summary['rouge1']:.4f} | {summary['rouge2']:.4f} | {summary['rougeL']:.4f} | "
            f"{summary['bertscore_f1']:.4f} | {summary['exact_match']:.2%} | {summary['normalized_match']:.2%} | "
            f"{summary['median_prediction_words']:g} |"
        )
    lines += ["", "| Comparison | ROUGE-L change [95% CI] | p | BERTScore change [95% CI] | p |", "|---|---|---|---|---|"]
    for label, metrics in report["comparisons"].items():
        rouge_l, bert = metrics["rougeL"], metrics["bertscore_f1"]
        lines.append(
            f"| {label} | {rouge_l['delta']:+.4f} [{rouge_l['ci95'][0]:+.4f}, {rouge_l['ci95'][1]:+.4f}] | "
            f"{rouge_l['p_value']:.3f} | {bert['delta']:+.4f} [{bert['ci95'][0]:+.4f}, {bert['ci95'][1]:+.4f}] | "
            f"{bert['p_value']:.3f} |"
        )
    table = "\n".join(lines)
    (output_dir / "results.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
