"""Match main's LoRA budget while learning with/without Wikipedia background."""
import argparse
import json
import math
import os
import random
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from retrieval_experiment import (MODEL, REVISION, ROOT, SEED, digest, prepare,
                                  prompt, read_jsonl, write_json)

RUN = ROOT / "data/lora_retrieval_matched"
SYSTEMS = ("control", "wiki")
EVALUATED = ("keywords_original", *SYSTEMS)
SOURCE_FILES = ("finetune_retrieval.py", "finetune.py", "finetune_context.py",
                "baseline.py", "retrieval_experiment.py", "wiki_retrieval.py")


def training_prompt(article, system):
    if system not in SYSTEMS:
        raise ValueError(system)
    return prompt(article, "keywords_" + system)


def settings():
    reference = json.loads((ROOT / "data/lora_keywords/metrics.json").read_text())
    keys = ("model", "revision", "seed", "training_examples", "rank", "lora_alpha",
            "learning_rate", "optimizer_steps")
    selected = {key: reference[key] for key in keys}
    if (selected["model"], selected["revision"], selected["seed"]) != (MODEL, REVISION, SEED):
        raise ValueError("Reference model/seed changed")
    if selected["training_examples"] != 4 * selected["optimizer_steps"]:
        raise ValueError("Reference accumulation budget differs")
    if selected["lora_alpha"] != 2 * selected["rank"]:
        raise ValueError("Reference LoRA alpha differs")
    return {**selected, "accumulation_steps": 4, "micro_batch_size": 1,
            "epochs": 1, "target_modules": ["q_proj", "v_proj"],
            "optimizer": "AdamW (same defaults and loop as finetune.py)",
            "initialization": "fresh LoRA from the pinned base model for both conditions",
            "generation": {"do_sample": False, "max_new_tokens": 64, "enable_thinking": False}}


def verify_run():
    config = json.loads((RUN / "manifest.json").read_text())
    if config["settings"] != settings():
        raise ValueError("Training settings changed")
    for filename, expected in config["source_sha256"].items():
        if digest(ROOT / filename) != expected:
            raise ValueError(f"Frozen source changed: {filename}")
    for split, expected in config["input_sha256"].items():
        if digest(RUN / split / "inputs.json") != expected:
            raise ValueError(f"Frozen inputs changed: {split}")
    for name, expected in config["keywords_adapter_sha256"].items():
        if digest(ROOT / "data/lora_keywords/adapter" / name) != expected:
            raise ValueError("Original keywords adapter changed")
    return config


def prepare_run():
    if (RUN / "manifest.json").exists():
        verify_run()
        print("Prepared inputs and protocol already match.", flush=True)
        return
    config = settings()
    training = random.Random(SEED).sample(
        read_jsonl(ROOT / "data/processed/train.jsonl"), config["training_examples"])
    selected = [{"id": r["id"], "abstract": r["abstract"], "keywords": r["keywords"],
                 "reference": r["headline"]} for r in training]
    train = prepare(selected, RUN / "train")
    input_files = {"train": digest(RUN / "train/inputs.json")}
    for split, existing in (("validation", "retrieval_validation100"), ("test", "retrieval_test_full")):
        source = ROOT / "data" / existing / "inputs.json"
        rows = json.loads(source.read_text())
        expected = read_jsonl(ROOT / "data/processed" / f"{split}.jsonl")
        if split == "validation":
            expected = random.Random(SEED).sample(expected, 100)
        projected = [{"id": r["id"], "abstract": r["abstract"], "keywords": r["keywords"],
                      "reference": r["headline"]} for r in expected]
        if [{k: r[k] for k in projected[0]} for r in rows] != projected:
            raise ValueError(f"Existing {split} snapshot differs from original split/sample")
        if {r["id"] for r in train} & {r["id"] for r in rows}:
            raise ValueError("Training/evaluation ID overlap")
        if {r["abstract"].casefold() for r in train} & {r["abstract"].casefold() for r in rows}:
            raise ValueError("Training/evaluation abstract overlap")
        write_json(RUN / split / "inputs.json", rows)
        input_files[split] = digest(RUN / split / "inputs.json")
    write_json(RUN / "manifest.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "main_commit": "362c42af30344d61cc9b791dbb90d6c482a8070e",
        "fact_retrieval_commit": "9ab009bda39cd567bb6926e63b6eee553900e884",
        "settings": config, "systems": SYSTEMS,
        "source_sha256": {name: digest(ROOT / name) for name in SOURCE_FILES},
        "input_sha256": input_files,
        "training_ids": [r["id"] for r in train],
        "training_wiki_coverage": mean(bool(r["wiki_context"]) for r in train),
        "validation_selection": "Same seed-50 sample of 100 used by main's keywords evaluation",
        "primary_comparison": "wiki minus freshly trained control; identical prompt except context",
        "primary_metric": "validation ROUGE-L; fixed upstream settings, no hyperparameter search",
        "test_policy": "Evaluate the fixed configuration after validation; test was previously inspected for inference-only retrieval, so this is a reused benchmark, not a fresh blind holdout.",
        "baseline_predictions": "Regenerated from main's saved keywords adapter on the same GPU type and runtime as the new adapters",
        "keywords_adapter_sha256": {name: digest(ROOT / "data/lora_keywords/adapter" / name)
            for name in ("adapter_config.json", "adapter_model.safetensors")},
    })
    print(f"Prepared matched run: {config['training_examples']} training examples", flush=True)


def load_runtime():
    import torch
    from dotenv import load_dotenv
    from transformers import set_seed
    load_dotenv(ROOT / ".env")
    if not torch.cuda.is_available():
        raise RuntimeError("Submit the GPU Slurm job")
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK", "8")))
    set_seed(SEED)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This matched experiment requires bfloat16")
    return torch, {"device": torch.cuda.get_device_name(), "dtype": "torch.bfloat16",
                   "versions": {p: version(p) for p in ("torch", "transformers", "peft")}}


def train_system(system):
    manifest = verify_run()
    config = manifest["settings"]
    out = RUN / system
    if (out / "training.json").exists():
        verify_adapter(system)
        print(f"Already trained: {system}", flush=True)
        return
    if (out / "adapter").exists():
        raise ValueError("Adapter exists without its completed training record")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from baseline import load_checkpoint
    from finetune import ACCUMULATION_STEPS, fit_adapter
    if ACCUMULATION_STEPS != config["accumulation_steps"]:
        raise ValueError("Accumulation mismatch")
    torch, runtime = load_runtime()
    tokenizer = load_checkpoint(AutoTokenizer, os.getenv("HF_TOKEN"))
    base = load_checkpoint(AutoModelForCausalLM, os.getenv("HF_TOKEN"), dtype=torch.bfloat16).to("cuda")
    rows = json.loads((RUN / "train/inputs.json").read_text())
    rows = [{**r, "headline": r["reference"]} for r in rows]
    started = datetime.now(timezone.utc).isoformat()
    adapter, loss = fit_adapter(base, tokenizer, rows, config["rank"], config["learning_rate"],
                                lambda r: training_prompt(r, system))
    if not math.isfinite(loss):
        raise ValueError("Training loss is not finite")
    trained = [(name, p) for name, p in adapter.named_parameters() if p.requires_grad]
    if any(not bool(torch.isfinite(p).all()) for _, p in trained):
        raise ValueError("Nonfinite adapter parameters")
    b_norm = sum(float(p.detach().float().norm()) for name, p in trained if "lora_B" in name)
    if not b_norm > 0:
        raise ValueError("LoRA weights did not update")
    adapter.save_pretrained(out / "adapter", save_embedding_layers=False)
    write_json(out / "training.json", {
        **config, "condition": system, "runtime": runtime, "mean_training_loss": loss,
        "started_at_utc": started, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "trainable_parameters": sum(p.numel() for _, p in trained), "lora_B_norm_sum": b_norm,
        "manifest_sha256": digest(RUN / "manifest.json"),
        "adapter_sha256": {f: digest(out / "adapter" / f) for f in
                            ("adapter_config.json", "adapter_model.safetensors")},
    })
    print(f"TRAINING_COMPLETE {system}: mean loss={loss:.6f}", flush=True)


def verify_adapter(system):
    report = json.loads((RUN / system / "training.json").read_text())
    if report["manifest_sha256"] != digest(RUN / "manifest.json"):
        raise ValueError("Training record belongs to a different protocol")
    for name, expected in report["adapter_sha256"].items():
        if digest(RUN / system / "adapter" / name) != expected:
            raise ValueError("Adapter has changed")
    return report


def shard_indices(size, shard, shards):
    if shards < 1 or not 0 <= shard < shards:
        raise ValueError("Invalid shard")
    return range(size * shard // shards, size * (shard + 1) // shards)


def generate(system, split, shard=0, shards=1):
    verify_run()
    training = verify_adapter("control" if system == "keywords_original" else system)
    rows = json.loads((RUN / split / "inputs.json").read_text())
    destination = RUN / system / split
    indices = shard_indices(len(rows), shard, shards)
    pending = []
    for i in indices:
        path = destination / "examples" / f"{i:06d}.json"
        if path.exists():
            existing = json.loads(path.read_text())
            if existing["id"] != rows[i]["id"] or existing["reference"] != rows[i]["reference"]:
                raise ValueError("Prediction identity differs")
            if not isinstance(existing.get("prediction"), str):
                raise ValueError("Missing prediction")
        else:
            pending.append(i)
    if not pending:
        print(f"Generation already complete: {system}/{split}, shard {shard}", flush=True)
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from baseline import load_checkpoint, generate_from_prompt
    torch, runtime = load_runtime()
    if runtime != training["runtime"]:
        raise ValueError("Inference runtime differs from training runtime")
    tokenizer = load_checkpoint(AutoTokenizer, os.getenv("HF_TOKEN"))
    base = load_checkpoint(AutoModelForCausalLM, os.getenv("HF_TOKEN"), dtype=torch.bfloat16).to("cuda")
    adapter_path = ROOT / "data/lora_keywords/adapter" if system == "keywords_original" else RUN / system / "adapter"
    adapter = PeftModel.from_pretrained(base, adapter_path).eval()
    for j, i in enumerate(pending, 1):
        r = rows[i]
        with torch.inference_mode():
            text = prompt(r, "keywords_original") if system == "keywords_original" else training_prompt(r, system)
            prediction = generate_from_prompt(text, tokenizer, adapter)
        write_json(destination / "examples" / f"{i:06d}.json", {
            "id": r["id"], "reference": r["reference"], "prediction": prediction})
        if j % 25 == 0 or j == len(pending):
            print(f"Generated {system}/{split}, shard {shard}: {j}/{len(pending)}", flush=True)


def score_split(split):
    import numpy as np
    import torch
    from rouge_score import rouge_scorer
    from baseline import evaluate
    from audit_retrieval import clustered_bootstrap
    manifest = verify_run()
    training = {s: verify_adapter(s) for s in SYSTEMS}
    if training["control"]["runtime"] != training["wiki"]["runtime"]:
        raise ValueError("The two training runtimes differ")
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK", "8")))
    rows = json.loads((RUN / split / "inputs.json").read_text())
    predictions = []
    for i, r in enumerate(rows):
        combined = {**r}
        for s in EVALUATED:
            value = json.loads((RUN / s / split / "examples" / f"{i:06d}.json").read_text())
            if (value["id"], value["reference"]) != (r["id"], r["reference"]):
                raise ValueError("Misaligned generation")
            combined[s] = value["prediction"]
        predictions.append(combined)
    output = RUN / split
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in predictions:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    results = {}
    for s in EVALUATED:
        results[s] = evaluate([{"reference": r["reference"], "prediction": r[s]} for r in predictions])
        print(f"Scored {split}/{s}: {results[s]}", flush=True)
    keys = ("rouge1", "rouge2", "rougeL")
    scorer = rouge_scorer.RougeScorer(keys, use_stemmer=True)
    per_article = {}
    for s in EVALUATED:
        per_article[s] = np.asarray([[value[k].fmeasure for k in keys]
            for r in predictions for value in [scorer.score(r["reference"], r[s])]])
        for j, k in enumerate(keys):
            if abs(float(per_article[s][:, j].mean()) - results[s][k]) > 1e-12:
                raise ValueError("ROUGE reproducibility check failed")
    comparisons = {}
    for left, right in (("control", "wiki"), ("keywords_original", "wiki")):
        bootstrap = clustered_bootstrap(per_article[right] - per_article[left], [r["abstract"] for r in rows])
        bootstrap["metrics"] = {k: {"delta": bootstrap["mean_delta"][j], "ci95": bootstrap["ci95"][j]}
                                for j, k in enumerate(keys)}
        comparisons[f"{right}_minus_{left}"] = bootstrap
    leakage = {}
    for other in ("train", "validation", "test"):
        if other == split:
            continue
        other_rows = read_jsonl(ROOT / "data/processed" / f"{other}.jsonl")
        leakage[other] = {
            "ids": len({r["id"] for r in rows} & {r["id"] for r in other_rows}),
            "abstracts": len({r["abstract"].casefold() for r in rows} & {r["abstract"].casefold() for r in other_rows})}
    if any(n for counts in leakage.values() for n in counts.values()):
        raise ValueError("Evaluation split overlaps another split")
    coverage = mean(bool(r["wiki_context"]) for r in rows)
    report = {"status": "complete", "split": split, "examples": len(rows),
              "settings": manifest["settings"], "wiki_coverage": coverage,
              "systems": results, "paired_cluster_bootstrap": comparisons,
              "training_mean_loss": {s: training[s]["mean_training_loss"] for s in SYSTEMS},
              "checks": {"source_adapter_and_input_hashes": True, "prediction_alignment": True,
                         "rouge_reproduction": True, "split_overlap": leakage},
              "test_policy": manifest["test_policy"],
              "bertscore_model": "sentence-transformers/all-MiniLM-L6-v2; layer 6; unrescaled F1"}
    write_json(output / "metrics.json", report)
    import csv
    with (output / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["system", *results["wiki"]])
        writer.writeheader()
        for s, values in results.items():
            writer.writerow({"system": s, **values})
    lines = [f"# Matched Wikipedia LoRA evaluation: {split}", "",
        f"{len(rows)} examples; Wikipedia coverage {coverage:.2%}. Scores multiplied by 100.", "",
        "Both new adapters start from the pinned base model: 1,024 examples, one epoch,",
        "256 AdamW updates, seed 50, rank 8, alpha 16, learning rate 2e-4, q_proj/v_proj.",
        "The original keywords adapter is the saved main-branch baseline.", "",
        "| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | MiniLM BERTScore-F1 | Exact match |",
        "|---|---:|---:|---:|---:|---:|"]
    for s, values in results.items():
        line = " | ".join(f"{100*values[k]:.2f}" for k in (*keys, "bertscore_f1", "exact_match"))
        lines.append(f"| {s} | {line} |")
    for comparison, values in comparisons.items():
        lines += ["", f"## {comparison}", "", "Paired abstract-group bootstrap, 20,000 draws, unadjusted 95% intervals.",
                  "", "| Metric | Difference (points) | 95% interval |", "|---|---:|---:|"]
        for k, value in values["metrics"].items():
            lo, hi = value["ci95"]
            lines.append(f"| {k} | {100*value['delta']:+.2f} | [{100*lo:.2f}, {100*hi:.2f}] |")
    primary = comparisons["wiki_minus_control"]["metrics"]["rougeL"]
    lo, hi = primary["ci95"]
    conclusion = ("The ROUGE-L interval includes zero; this run does not establish an improvement."
                  if lo <= 0 <= hi else
                  ("ROUGE-L improves in this fixed-model comparison." if lo > 0 else
                   "ROUGE-L decreases in this fixed-model comparison."))
    lines += ["", "## Interpretation and limitations", "", conclusion,
              "Source, adapter and input hashes, prediction alignment, ROUGE reproduction, and split-overlap checks passed.",
              "Only one training seed was run; intervals do not measure training variability.",
              "ROUGE/BERTScore measure similarity to the NYT reference, not verified factual correctness.",
              "Wikipedia is a current snapshot and may contain facts newer than the historical articles.",
              manifest["test_policy"]]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": "complete", "split": split, "systems": results,
                      "primary_rougeL": primary}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "generate", "score"))
    parser.add_argument("--system", choices=EVALUATED)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.stage in ("train", "generate") and args.system is None:
        parser.error("--system is required for training/generation")
    if args.stage == "train" and args.system not in SYSTEMS:
        parser.error("Only control/wiki are newly trained; keywords_original uses main's saved adapter")
    if args.stage == "prepare":
        prepare_run()
    elif args.stage == "train":
        train_system(args.system)
    elif args.stage == "generate":
        generate(args.system, args.split, args.shard, args.shards)
    else:
        score_split(args.split)


if __name__ == "__main__":
    main()
