"""Verify complete outputs and compute paired confidence intervals by abstract group."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer

from retrieval_experiment import ROOT, SYSTEMS, read_jsonl, write_json


def clustered_bootstrap(differences, abstracts, draws=20000, seed=50):
    groups = defaultdict(list)
    for i, abstract in enumerate(abstracts):
        groups[abstract.casefold()].append(i)
    indices = list(groups.values())
    differences = np.asarray(differences, dtype=np.float64)
    sums = np.asarray([differences[group].sum(axis=0) for group in indices])
    sizes = np.asarray([len(group) for group in indices])
    rng = np.random.default_rng(seed)
    bootstrap = np.empty((draws, differences.shape[1]))
    for start in range(0, draws, 250):
        stop = min(start + 250, draws)
        selected = rng.integers(0, len(indices), size=(stop - start, len(indices)))
        bootstrap[start:stop] = sums[selected].sum(axis=1) / sizes[selected].sum(axis=1)[:, None]
    bounds = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    return {"groups": len(indices), "largest_group": max(map(len, indices)),
            "draws": draws, "seed": seed, "unit": "casefolded abstract",
            "mean_delta": differences.mean(axis=0).tolist(),
            "ci95": bounds.T.tolist(),
            "method": "paired cluster percentile; article-weighted mean; unadjusted per-metric intervals"}


def audit(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "manifest.json").read_text())
    metrics = json.loads((directory / "metrics.json").read_text())
    inputs = json.loads((directory / "inputs.json").read_text())
    rows = read_jsonl(directory / "predictions.jsonl")
    if len(rows) != len(inputs) or [r["id"] for r in rows] != manifest["ids"]:
        raise ValueError("Prediction count/order differs from manifest")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate prediction IDs")
    for row, original in zip(rows, inputs):
        if any(row[key] != original[key] for key in ("id", "reference", "abstract", "keywords", "wiki_context")):
            raise ValueError("Frozen input mismatch")
        if not row["wiki_context"] and row["keywords_control"] != row["keywords_wiki"]:
            raise ValueError("Empty-context treatment changed a prediction")
    for name, expected in manifest["source_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source changed: {name}")
    for name, expected in manifest["adapter_sha256"].items():
        if hashlib.sha256((ROOT / "data/lora_keywords/adapter" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Adapter changed: {name}")
    keys = ("rouge1", "rouge2", "rougeL")
    scorer = rouge_scorer.RougeScorer(keys, use_stemmer=True)
    scores = np.asarray([[
        [scorer.score(r["reference"], r[system])[metric].fmeasure for metric in keys]
        for system in SYSTEMS] for r in rows])
    for i, system in enumerate(SYSTEMS):
        for j, metric in enumerate(keys):
            if abs(float(scores[:, i, j].mean()) - metrics["systems"][system][metric]) > 1e-12:
                raise ValueError(f"Reported ROUGE does not reproduce: {system}, {metric}")
    abstracts = [r["abstract"] for r in rows]
    difference = scores[:, 2] - scores[:, 1]
    clustered = clustered_bootstrap(difference, abstracts)
    clustered["metrics"] = {
        k: {"delta": clustered["mean_delta"][i], "ci95": clustered["ci95"][i]}
        for i, k in enumerate(keys)
    }
    covered = np.asarray([bool(r["wiki_context"]) for r in rows])
    strata = {}
    for name, mask in (("with_retrieved_context", covered), ("without_retrieved_context", ~covered)):
        strata[name] = {"examples": int(mask.sum()), "systems": {}}
        if mask.any():
            strata[name]["systems"] = {
                s: {k: float(scores[mask, i, j].mean()) for j, k in enumerate(keys)}
                for i, s in enumerate(SYSTEMS)
            }
    leakage = {}
    if manifest["split"] == "test":
        ids = {r["id"] for r in rows}
        abstract_keys = {r["abstract"].casefold() for r in rows}
        for split in ("train", "validation"):
            other = read_jsonl(ROOT / f"data/processed/{split}.jsonl")
            leakage[split] = {
                "overlapping_ids": len(ids & {r["id"] for r in other}),
                "overlapping_abstracts": len(abstract_keys & {r["abstract"].casefold() for r in other}),
            }
        if any(value for check in leakage.values() for value in check.values()):
            raise ValueError("Test overlaps train or validation")
    order = np.argsort(difference[:, 2])
    examples = {}
    for name, selected in (("largest_rougeL_losses", order[:5]), ("largest_rougeL_gains", order[-5:][::-1])):
        examples[name] = [{
            **{k: rows[int(i)][k] for k in
               ("id", "abstract", "keywords", "reference", "wiki_context", "keywords_control", "keywords_wiki")},
            "rougeL_delta": float(difference[int(i), 2]),
        } for i in selected]
    report = {
        "status": "passed", "split": manifest["split"], "examples": len(rows),
        "unique_ids": len({r["id"] for r in rows}), "context_examples": int(covered.sum()),
        "empty_context_predictions_identical": True,
        "source_and_adapter_hashes_verified": True,
        "rouge_recomputed_within_tolerance": 1e-12,
        "split_leakage": leakage,
        "retrieval_effect_cluster_bootstrap": clustered,
        "context_strata": strata, "examples_by_rougeL_change": examples,
        "limitations": [
            "Inference-time retrieval with a fixed existing keywords LoRA adapter; no retrieval fine-tuning.",
            "Wikipedia reflects retrieval time, not each historical article date.",
            "ROUGE and BERTScore measure reference similarity, not verified factual correctness.",
            "Intervals condition on this trained model and dataset; not variation across training seeds.",
            "Per-metric intervals have not been corrected for multiple comparisons.",
        ],
    }
    write_json(directory / "audit.json", report)
    lines = [
        f"# Retrieval evaluation: {manifest['split']}", "",
        f"Examples: {len(rows)}. Wikipedia context coverage: {covered.mean():.2%}.", "",
        "All scores below are multiplied by 100.", "",
        "| Condition | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore-F1 | Exact match |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in SYSTEMS:
        m = metrics["systems"][s]
        values = " | ".join(f"{100*m[k]:.2f}" for k in (*keys, "bertscore_f1", "exact_match"))
        lines.append(f"| {s} | {values} |")
    lines += ["", "Primary comparison: keywords_wiki minus keywords_control.",
              "Paired 95% intervals resample abstract groups; intervals are per metric.", "",
              "| Metric | Difference (points) | 95% interval |", "|---|---:|---:|"]
    for key, value in clustered["metrics"].items():
        lo, hi = value["ci95"]
        lines.append(f"| {key} | {100*value['delta']:+.2f} | [{100*lo:.2f}, {100*hi:.2f}] |")
    lines += ["", "## Checks", "", "Input IDs/order, frozen source/adapter hashes, empty-context equivalence, and ROUGE reproduction passed."]
    if leakage:
        lines.append("No ID or abstract overlap with the reconstructed train or validation splits.")
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in report["limitations"]]
    (directory / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "split", "examples", "context_examples",
                                           "split_leakage", "retrieval_effect_cluster_bootstrap")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    audit(parser.parse_args().run_dir)
