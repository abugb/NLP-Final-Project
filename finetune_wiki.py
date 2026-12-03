"""Train with keywords plus Wikipedia background and compare with the saved keywords adapter.

Needs the enrich_wiki.py outputs:
    python enrich_wiki.py --splits train validation --train-sample 1024
"""

import argparse
import json
import os
import random
from importlib.metadata import version
from pathlib import Path

import torch
from dotenv import load_dotenv
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import MODEL, REVISION, SEED, VALIDATION_SIZE, evaluate, generate_from_prompt, load_checkpoint
from finetune import ACCUMULATION_STEPS, fit_adapter, load_split
from finetune_context import context_prompt


def wiki_prompt(article):
    """Keywords prompt plus the Wikipedia background; falls back to context_prompt when there is none."""
    if not article["wiki_context"]:
        return context_prompt(article)
    keywords = ", ".join(article["keywords"]) or "None"
    return (
        "Write one concise New York Times-style headline based on this abstract, its keywords, "
        "and background information. Use ONLY facts supported by the provided text. "
        "Return just the headline.\n\n"
        f"Abstract: {article['abstract']}\nKeywords: {keywords}\n{article['wiki_context']}"
    )


def attach_wiki(articles, wiki_path):
    """Copy wiki_context onto the sampled articles by id, so the samples match the other adapters exactly."""
    if not wiki_path.is_file():
        raise SystemExit(f"Missing {wiki_path}. Run python enrich_wiki.py first (see this file's docstring).")
    contexts = {row["id"]: row["wiki_context"] for row in load_split(wiki_path)}
    missing = [article["id"] for article in articles if article["id"] not in contexts]
    if missing:
        raise SystemExit(f"{len(missing)} sampled articles are missing from {wiki_path}, e.g. {missing[0]}.")
    return [{**article, "wiki_context": contexts[article["id"]]} for article in articles]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evaluate-only", action="store_true", help="Compare the existing adapters without training.")
    args = parser.parse_args()
    project_dir = Path(__file__).resolve().parent
    load_dotenv(project_dir / ".env")
    token = os.getenv("HF_TOKEN")
    data_dir = project_dir / "data"
    reference_dir = data_dir / "lora_keywords"
    adapter_dir = reference_dir / "adapter"
    if not (adapter_dir / "adapter_model.safetensors").is_file() or not (reference_dir / "metrics.json").is_file():
        raise SystemExit("Run python finetune_context.py to create the keywords adapter and metrics first.")
    reference = json.loads((reference_dir / "metrics.json").read_text(encoding="utf-8"))
    rank = reference["rank"]
    learning_rate = reference["learning_rate"]
    train_size = reference["training_examples"]
    if (reference["model"], reference["revision"], reference["seed"]) != (MODEL, REVISION, SEED):
        raise SystemExit("The saved adapter's base model, revision, or seed differs from the training code.")
    if (train_size != reference["optimizer_steps"] * ACCUMULATION_STEPS
        or reference["lora_alpha"] != 2 * rank):
        raise SystemExit("The saved adapter's accumulation steps or LoRA alpha differ from the training code.")

    training_settings = {
        "model": MODEL,
        "revision": REVISION,
        "seed": SEED,
        "training_examples": train_size,
        "rank": rank,
        "lora_alpha": 2 * rank,
        "learning_rate": learning_rate,
        "optimizer_steps": reference["optimizer_steps"],
    }
    processed_dir = data_dir / "processed"
    validation = random.Random(SEED).sample(load_split(processed_dir / "validation.jsonl"), VALIDATION_SIZE)
    validation = attach_wiki(validation, processed_dir / "validation_wiki.jsonl")

    output_dir = data_dir / "lora_wiki"
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = load_checkpoint(AutoTokenizer, token)
    base = load_checkpoint(AutoModelForCausalLM, token, dtype=dtype).to(device)
    if args.evaluate_only:
        previous = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in training_settings.items()):
            raise SystemExit("The saved wiki run used different training settings from the keywords run.")
        loss = previous["mean_training_loss"]
        adapter = PeftModel.from_pretrained(base, output_dir / "adapter")
    else:
        training = random.Random(SEED).sample(load_split(processed_dir / "train.jsonl"), train_size)
        training = attach_wiki(training, processed_dir / f"train_sample{train_size}_wiki.jsonl")
        adapter, loss = fit_adapter(base, tokenizer, training, rank, learning_rate, wiki_prompt)
        adapter.save_pretrained(output_dir / "adapter", save_embedding_layers=False)
        print(f"Saved wiki adapter to {output_dir / 'adapter'}")

    adapter.load_adapter(adapter_dir, adapter_name="keywords")
    adapter.eval()
    rows = []
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8", buffering=1) as output:
        for index, article in enumerate(validation, start=1):
            adapter.set_adapter("keywords", inference_mode=True)
            keywords_only = generate_from_prompt(context_prompt(article), tokenizer, adapter)
            adapter.set_adapter("default", inference_mode=True)
            with_wiki = generate_from_prompt(wiki_prompt(article), tokenizer, adapter)
            row = {
                "id": article["id"],
                "abstract": article["abstract"],
                "keywords": article["keywords"],
                "wiki_context": article["wiki_context"],
                "reference": article["headline"],
                "keywords_only": keywords_only,
                "with_wiki": with_wiki,
            }
            rows.append(row)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            if index % 10 == 0:
                print(f"Compared {index}/{len(validation)} validation examples")

    # Retrieval can only change articles that got background text, so also report that subset.
    with_background = [row for row in rows if row["wiki_context"]]
    report = {
        **training_settings,
        "validation_examples": len(validation),
        "validation_with_background": len(with_background),
        "mean_training_loss": loss,
        "context_fields": ["keywords", "wiki_context"],
        "comparison_adapter": "data/lora_keywords/adapter",
        "device": device,
        "dtype": str(dtype),
        "versions": {package: version(package) for package in ("torch", "transformers", "peft", "bert-score", "rouge-score")},
    }
    for name in ("keywords_only", "with_wiki"):
        report[name] = evaluate([{"reference": row["reference"], "prediction": row[name]} for row in rows])
        report[f"{name}_with_background"] = evaluate(
            [{"reference": row["reference"], "prediction": row[name]} for row in with_background]
        )
    metrics = json.dumps(report, indent=2)
    (output_dir / "metrics.json").write_text(metrics + "\n", encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
