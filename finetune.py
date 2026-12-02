"""Train and evaluate an abstract-only LoRA pilot with Qwen3.5-2B."""

import argparse
import json
import os
import random
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import mean

import torch
from dotenv import load_dotenv
from peft import LoraConfig, PeftModel, get_peft_model
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from baseline import MODEL, REVISION, SEED, VALIDATION_SIZE, evaluate, generate_headline, headline_prompt, load_checkpoint

TRAIN_SIZE = 1024
ACCUMULATION_STEPS = 4
LEARNING_RATE = 2e-4
LORA_RANK = 8


def load_split(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def train(model, tokenizer, articles, learning_rate, prompt_for_article=None):
    if prompt_for_article is None:
        prompt_for_article = lambda article: headline_prompt(article["abstract"])
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
    )
    losses = []
    for step, article in enumerate(articles, start=1):
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_for_article(article)}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=True,
        )["input_ids"]
        headline_ids = tokenizer.encode(
            article["headline"] + tokenizer.eos_token, add_special_tokens=False
        )
        input_ids = torch.tensor([prompt_ids + headline_ids], device=model.device)
        labels = input_ids.clone()
        labels[:, :len(prompt_ids)] = -100
        loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss
        (loss / ACCUMULATION_STEPS).backward()
        losses.append(loss.item())
        if step % ACCUMULATION_STEPS == 0:
            optimizer.step()
            optimizer.zero_grad()
        if step % 32 == 0:
            print(f"Trained {step}/{len(articles)} examples, recent loss {mean(losses[-32:]):.3f}")
    model.gradient_checkpointing_disable()
    model.eval()
    return losses


def fit_adapter(model, tokenizer, articles, rank, learning_rate, prompt_for_article=None):
    set_seed(SEED)
    config = LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=2 * rank, target_modules=["q_proj", "v_proj"]
    )
    adapter = get_peft_model(model, config, revision=REVISION)
    adapter.print_trainable_parameters()
    losses = train(adapter, tokenizer, articles, learning_rate, prompt_for_article)
    return adapter, mean(losses)


def grid_search(model, tokenizer, train_rows, validation, adapter_dir):
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    trials = []
    best_score = -1
    for rank, learning_rate in product((4, LORA_RANK), (1e-4, LEARNING_RATE)):
        print(f"Grid trial: rank={rank}, learning_rate={learning_rate:g}")
        adapter, loss = fit_adapter(model, tokenizer, train_rows, rank, learning_rate)
        scores = []
        for article in validation:
            prediction = generate_headline(article["abstract"], tokenizer, adapter)
            scores.append(scorer.score(article["headline"], prediction)["rougeL"].fmeasure)
        rouge_l = mean(scores)
        trials.append({
            "rank": rank,
            "lora_alpha": 2 * rank,
            "learning_rate": learning_rate,
            "mean_training_loss": loss,
            "validation_rougeL": rouge_l,
        })
        print(f"Validation ROUGE-L: {rouge_l:.4f}")
        if rouge_l > best_score:
            best_score = rouge_l
            adapter.save_pretrained(adapter_dir)
        model = adapter.unload()
    return PeftModel.from_pretrained(model, adapter_dir).eval(), trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", action="store_true", help="Try four rank and learning-rate pairs.")
    parser.add_argument("--full-validation", action="store_true", help="Score all validation articles.")
    args = parser.parse_args()
    project_dir = Path(__file__).resolve().parent
    load_dotenv(project_dir / ".env")
    token = os.getenv("HF_TOKEN")
    if not token:
        parser.error("Set HF_TOKEN in the project's .env file.")

    set_seed(SEED)
    data_dir = project_dir / "data"
    train_rows = random.Random(SEED).sample(load_split(data_dir / "processed/train.jsonl"), TRAIN_SIZE)
    validation = load_split(data_dir / "processed/validation.jsonl")
    validation_sample = random.Random(SEED).sample(validation, VALIDATION_SIZE)
    if not args.full_validation:
        validation = validation_sample

    run = "full_validation" if args.full_validation else "pilot"
    output_dir = data_dir / (f"lora_grid_{run}" if args.grid else f"lora_{run}")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = load_checkpoint(AutoTokenizer, token)
    model = load_checkpoint(AutoModelForCausalLM, token, dtype=dtype).to(device)
    adapter_dir = output_dir / "adapter"
    if args.grid:
        model, trials = grid_search(model, tokenizer, train_rows, validation_sample, adapter_dir)
        selected = max(trials, key=lambda trial: trial["validation_rougeL"])
    else:
        model, loss = fit_adapter(model, tokenizer, train_rows, LORA_RANK, LEARNING_RATE)
        model.save_pretrained(adapter_dir)
        selected = {
            "rank": LORA_RANK,
            "lora_alpha": 2 * LORA_RANK,
            "learning_rate": LEARNING_RATE,
            "mean_training_loss": loss,
        }

    base_rows, tuned_rows = [], []
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8", buffering=1) as output:
        for index, article in enumerate(validation, start=1):
            abstract = article["abstract"]
            with model.disable_adapter():
                base = generate_headline(abstract, tokenizer, model)
            tuned = generate_headline(abstract, tokenizer, model)
            reference = article["headline"]
            base_rows.append({"reference": reference, "prediction": base})
            tuned_rows.append({"reference": reference, "prediction": tuned})
            prediction = dict(id=article["id"], abstract=abstract, reference=reference, base=base, lora=tuned)
            output.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            if index % 10 == 0:
                print(f"Compared {index}/{len(validation)} validation examples")

    report = {
        "model": MODEL,
        "revision": REVISION,
        "seed": SEED,
        "device": device,
        "dtype": str(dtype),
        "versions": {package: version(package) for package in ("torch", "transformers", "peft", "bert-score", "rouge-score")},
        "training_examples": len(train_rows),
        "validation_examples": len(validation),
        **selected,
        "optimizer_steps": TRAIN_SIZE // ACCUMULATION_STEPS,
        "base": evaluate(base_rows),
        "lora": evaluate(tuned_rows),
    }
    if args.grid:
        report["grid_validation_examples"] = len(validation_sample)
        report["grid_trials"] = trials
    metrics = json.dumps(report, indent=2)
    (output_dir / "metrics.json").write_text(metrics + "\n", encoding="utf-8")
    print(metrics)
    print(f"Saved experiment to {output_dir}")


if __name__ == "__main__":
    main()
