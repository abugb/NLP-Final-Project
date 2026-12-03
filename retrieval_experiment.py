"""Paired Wikipedia ablation using the existing keywords LoRA adapter."""
import argparse
import csv
import hashlib
import json
import os
import random
from importlib.metadata import version
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
SEED = 50
SYSTEMS = ("keywords_original", "keywords_control", "keywords_wiki")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_rows(path, limit):
    source = read_jsonl(path)
    rows = [{
        "id": r["id"], "abstract": r["abstract"], "keywords": r["keywords"],
        "reference": r.get("reference", r.get("headline")),
    } for r in source]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Input must contain nonempty, unique article IDs")
    for r in rows:
        if not all(isinstance(r[k], str) and r[k].strip() for k in ("id", "abstract", "reference")):
            raise ValueError("Missing input text or reference")
        if not isinstance(r["keywords"], list) or not all(isinstance(k, str) for k in r["keywords"]):
            raise ValueError("Keywords must be a list of strings")
    if limit < 0 or limit > len(rows):
        raise ValueError("Limit is outside the dataset size; use 0 for all")
    return random.Random(SEED).sample(rows, limit) if 0 < limit < len(rows) else rows


def prompt(article, system):
    keywords = ", ".join(article["keywords"]) or "None"
    text = (
        "Write one concise New York Times-style headline based on this abstract and its keywords. "
        "Use ONLY facts supported by the abstract or keywords. Return just the headline.\n\n"
        f"Abstract: {article['abstract']}\nKeywords: {keywords}"
    )
    if system == "keywords_original":
        return text
    if system not in SYSTEMS:
        raise ValueError(system)
    background = article.get("wiki_context", "") if system == "keywords_wiki" else ""
    return text + (
        "\n\nBackground may help disambiguate the entities already mentioned. "
        "Do not add events, numbers, dates or outcomes absent from the abstract and keywords.\n"
        + (background or "Background: None")
    )


def ensure_manifest(out, manifest):
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Run configuration changed. Use a new --run-dir.")
    else:
        write_json(path, manifest)


def prepare(rows, out):
    path = out / "inputs.json"
    if path.exists():
        prepared = json.loads(path.read_text())
        original = [{k: r[k] for k in ("id", "abstract", "keywords", "reference")} for r in prepared]
        if original != rows:
            raise ValueError("Saved inputs differ from the selected dataset")
        return prepared
    os.environ.setdefault("WIKI_USER_AGENT",
        "NYT-Headline-Research/0.1 (https://github.com/abugb/NLP-Final-Project) python-requests")
    from wiki_retrieval import get_nlp, entities_from_doc, lookup, build_context
    docs = get_nlp().pipe((r["abstract"] for r in rows), batch_size=64)
    found = [entities_from_doc(doc, r["keywords"]) for doc, r in zip(docs, rows)]
    entries = lookup([name for group in found for name, _ in group])
    prepared = [
        {**r, "wiki_entities": group, "wiki_context": build_context(group, entries)}
        for r, group in zip(rows, found)
    ]
    from datetime import datetime, timezone
    write_json(out / "wiki_snapshot.json", {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "entries": entries,
        "limitation": "Current Wikipedia summaries; not historical article-date snapshots.",
    })
    write_json(path, prepared)
    print(f"Prepared {len(rows)} examples; context coverage: "
          f"{sum(bool(r['wiki_context']) for r in prepared)}/{len(rows)}", flush=True)
    return prepared


def prediction_path(out, index):
    return out / "examples" / f"{index:06d}.json"


def checked_prediction(path, article):
    row = json.loads(path.read_text())
    if row["id"] != article["id"] or row["reference"] != article["reference"]:
        raise ValueError(f"Prediction identity mismatch: {path}")
    if any(not isinstance(row.get(k), str) for k in SYSTEMS):
        raise ValueError(f"Incomplete prediction: {path}")
    return row


def generate(rows, out, adapter):
    pending = []
    for i, article in enumerate(rows):
        path = prediction_path(out, i)
        if path.exists():
            checked_prediction(path, article)
        else:
            pending.append((i, article))
    if not pending:
        print("All predictions already exist.", flush=True)
        return
    import torch
    from dotenv import load_dotenv
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from baseline import load_checkpoint, generate_from_prompt
    import baseline
    if (baseline.MODEL, baseline.REVISION) != (MODEL, REVISION):
        raise ValueError("Base model configuration changed")
    if not torch.cuda.is_available():
        raise RuntimeError("Generation requires a GPU allocation; submit run_retrieval.sbatch")
    load_dotenv(ROOT / ".env")
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK", "8")))
    set_seed(SEED)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    runtime = {
        "device": torch.cuda.get_device_name(), "dtype": str(dtype),
        "versions": {p: version(p) for p in ("torch", "transformers", "peft")},
    }
    runtime_path = out / "generation_runtime.json"
    if runtime_path.exists() and json.loads(runtime_path.read_text()) != runtime:
        raise ValueError("Resume runtime differs; use a new run directory")
    write_json(runtime_path, runtime)
    token = os.getenv("HF_TOKEN")
    tokenizer = load_checkpoint(AutoTokenizer, token)
    base = load_checkpoint(AutoModelForCausalLM, token, dtype=dtype).to("cuda")
    model = PeftModel.from_pretrained(base, adapter).eval()
    for i, article in pending:
        result = {**article}
        with torch.inference_mode():
            for system in SYSTEMS:
                if system == "keywords_wiki" and not article["wiki_context"]:
                    result[system] = result["keywords_control"]
                else:
                    result[system] = generate_from_prompt(prompt(article, system), tokenizer, model)
        write_json(prediction_path(out, i), result)
        print(f"Generated {i + 1}/{len(rows)}: {article['id']}", flush=True)


def paired_rouge(rows, left, right):
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    diffs = []
    for r in rows:
        a, b = scorer.score(r["reference"], r[left]), scorer.score(r["reference"], r[right])
        diffs.append([b[k].fmeasure - a[k].fmeasure for k in ("rouge1", "rouge2", "rougeL")])
    rng = random.Random(SEED)
    samples = [[], [], []]
    for _ in range(10000):
        selected = [diffs[rng.randrange(len(rows))] for _ in rows]
        for j in range(3):
            samples[j].append(mean(d[j] for d in selected))
    result = {}
    for j, metric in enumerate(("rouge1", "rouge2", "rougeL")):
        ordered = sorted(samples[j])
        def quantile(p):
            location = (len(ordered) - 1) * p
            lo = int(location)
            hi = min(lo + 1, len(ordered) - 1)
            return ordered[lo] + (ordered[hi] - ordered[lo]) * (location - lo)
        result[metric] = {"delta": mean(d[j] for d in diffs),
                          "ci95": [quantile(0.025), quantile(0.975)]}
    return result


def score(rows, out, manifest):
    import torch
    from baseline import evaluate
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK", "8")))
    predictions = [checked_prediction(prediction_path(out, i), row) for i, row in enumerate(rows)]
    path = out / "predictions.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "status": "complete", "split": manifest["split"], "examples": len(rows),
        "model": MODEL, "revision": REVISION, "seed": SEED,
        "wiki_coverage": mean(bool(r["wiki_context"]) for r in rows),
        "mean_context_words": mean(len(r["wiki_context"].split()) for r in rows),
        "systems": {}, "versions": {p: version(p) for p in ("rouge-score", "bert-score", "transformers")},
        "bootstrap": {"draws": 10000, "seed": SEED, "unit": "article",
                      "method": "paired percentile; per-metric intervals without multiplicity adjustment"},
    }
    for system in SYSTEMS:
        report["systems"][system] = evaluate([
            {"reference": r["reference"], "prediction": r[system]} for r in predictions
        ])
        print(f"Scored {system}: {report['systems'][system]}", flush=True)
    report["retrieval_effect_vs_control"] = paired_rouge(predictions, "keywords_control", "keywords_wiki")
    report["prompt_effect_vs_original"] = paired_rouge(predictions, "keywords_original", "keywords_control")
    write_json(out / "metrics.json", report)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["system", *report["systems"][SYSTEMS[0]]])
        writer.writeheader()
        for system in SYSTEMS:
            writer.writerow({"system": system, **report["systems"][system]})
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "generate", "score", "all"), default="all")
    parser.add_argument("--input", type=Path, default=ROOT / "data/lora_keywords/predictions.jsonl")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--limit", type=int, default=100, help="0 means every example")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "data/retrieval_validation100")
    args = parser.parse_args()
    rows = select_rows(args.input, args.limit)
    out = args.run_dir.resolve()
    adapter = ROOT / "data/lora_keywords/adapter"
    manifest = {
        "input": str(args.input.resolve()), "input_sha256": digest(args.input),
        "split": args.split, "limit": args.limit, "ids": [r["id"] for r in rows],
        "model": MODEL, "revision": REVISION, "seed": SEED, "systems": SYSTEMS,
        "source_sha256": {p: digest(ROOT / p) for p in
                         ("retrieval_experiment.py", "baseline.py", "wiki_retrieval.py")},
        "adapter_sha256": {p: digest(adapter / p) for p in
                          ("adapter_config.json", "adapter_model.safetensors")},
        "generation": {"max_new_tokens": 64, "do_sample": False, "enable_thinking": False},
    }
    manifest = json.loads(json.dumps(manifest))
    ensure_manifest(out, manifest)
    if args.stage in ("prepare", "all"):
        prepared = prepare(rows, out)
    else:
        prepared = json.loads((out / "inputs.json").read_text())
        if [{k: r[k] for k in ("id", "abstract", "keywords", "reference")} for r in prepared] != rows:
            raise ValueError("Prepared input differs from selected data")
    if args.stage in ("generate", "all"):
        generate(prepared, out, adapter)
    if args.stage in ("score", "all"):
        score(prepared, out, manifest)


if __name__ == "__main__":
    main()
