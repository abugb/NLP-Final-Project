"""Train with article metadata and compare with the saved abstract-only adapter."""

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

from baseline import MODEL, REVISION, SEED, VALIDATION_SIZE, evaluate, generate_from_prompt, generate_headline, load_checkpoint
from finetune import ACCUMULATION_STEPS, fit_adapter, load_split


def context_prompt(article):
    category = article["category"] or "None"
    keywords = ", ".join(article["keywords"]) or "None"
    return (
        "Write one concise New York Times-style headline based on this abstract and its metadata. "
        "Use ONLY facts supported by the abstract, category, or keywords. Return just the headline.\n\n"
        f"Abstract: {article['abstract']}\nCategory: {category}\nKeywords: {keywords}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only", action="store_true", help="Compare the existing adapters without training.")
    args = parser.parse_args()
    project_dir = Path(__file__).resolve().parent
    load_dotenv(project_dir / ".env")
    token = os.getenv("HF_TOKEN")
    data_dir = project_dir / "data"
    reference_dir = data_dir / "lora_pilot"
    adapter_dir = reference_dir / "adapter"
    if not (adapter_dir / "adapter_model.safetensors").is_file() or not (reference_dir / "metrics.json").is_file():
        raise SystemExit("Run python finetune.py to create the abstract-only adapter and metrics first.")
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
    validation = random.Random(SEED).sample(
        load_split(data_dir / "processed/validation.jsonl"), VALIDATION_SIZE
    )

    output_dir = data_dir / "lora_context"
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = load_checkpoint(AutoTokenizer, token)
    base = load_checkpoint(AutoModelForCausalLM, token, dtype=dtype).to(device)
    if args.evaluate_only:
        previous = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in training_settings.items()):
            raise SystemExit("The saved context run used different training settings from the abstract-only run.")
        loss = previous["mean_training_loss"]
        adapter = PeftModel.from_pretrained(base, output_dir / "adapter")
    else:
        training = random.Random(SEED).sample(load_split(data_dir / "processed/train.jsonl"), train_size)
        adapter, loss = fit_adapter(base, tokenizer, training, rank, learning_rate, context_prompt)
        adapter.save_pretrained(output_dir / "adapter", save_embedding_layers=False)
        print(f"Saved context adapter to {output_dir / 'adapter'}")

    adapter.load_adapter(adapter_dir, adapter_name="abstract_only")
    adapter.eval()
    rows = []
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8", buffering=1) as output:
        for index, article in enumerate(validation, start=1):
            adapter.set_adapter("abstract_only", inference_mode=True)
            abstract_only = generate_headline(article["abstract"], tokenizer, adapter)
            adapter.set_adapter("default", inference_mode=True)
            with_context = generate_from_prompt(context_prompt(article), tokenizer, adapter)
            row = {
                "id": article["id"],
                "abstract": article["abstract"],
                "category": article["category"],
                "keywords": article["keywords"],
                "reference": article["headline"],
                "abstract_only": abstract_only,
                "with_context": with_context,
            }
            rows.append(row)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            if index % 10 == 0:
                print(f"Compared {index}/{len(validation)} validation examples")

    report = {
        **training_settings,
        "validation_examples": len(validation),
        "mean_training_loss": loss,
        "context_fields": ["category", "keywords"],
        "comparison_adapter": "data/lora_pilot/adapter",
        "device": device,
        "dtype": str(dtype),
        "versions": {package: version(package) for package in ("torch", "transformers", "peft", "bert-score", "rouge-score")},
    }
    for name in ("abstract_only", "with_context"):
        report[name] = evaluate([{"reference": row["reference"], "prediction": row[name]} for row in rows])
    metrics = json.dumps(report, indent=2)
    (output_dir / "metrics.json").write_text(metrics + "\n", encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
