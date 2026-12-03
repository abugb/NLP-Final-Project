"""Add a wiki_context column to the train/validation/test splits.

    python enrich_wiki.py                          # validation, test, then train
    python enrich_wiki.py --splits validation      # one split
    python enrich_wiki.py --stats-only             # just reprint stats and examples
    python enrich_wiki.py --splits train --train-sample 1024   # only the LoRA training subset

Reads data/processed/{split}.jsonl and writes data/processed/{split}_wiki.jsonl (originals
are never modified), adding two columns. With --train-sample N, only the N training articles
that finetune.py samples are enriched, written to train_sample{N}_wiki.jsonl.
    wiki_context   "Background: Name: ... | Name: ..." or "" if nothing reliable was found
    wiki_entities  the names that were looked up (for inspection and stats)
Safe to stop at any time: rerunning resumes after the last written row, and every
Wikipedia answer is cached in data/processed/wiki_cache.jsonl. Needs internet access.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from baseline import SEED
from wiki_retrieval import accept, build_context, entities_from_doc, get_nlp, load_cache, lookup

DATA_DIR = Path(__file__).resolve().parent / "data" / "processed"
CHUNK = 500


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def output_name(split, train_sample=None):
    return f"train_sample{train_sample}" if split == "train" and train_sample else split


def enrich(split, train_sample=None):
    rows = read_jsonl(DATA_DIR / f"{split}.jsonl")
    if split == "train" and train_sample:
        rows = random.Random(SEED).sample(rows, train_sample)  # same rows finetune.py trains on
    out_path = DATA_DIR / f"{output_name(split, train_sample)}_wiki.jsonl"
    done = sum(1 for _ in out_path.open(encoding="utf-8")) if out_path.exists() else 0
    if done:
        print(f"{split}: resuming after {done}/{len(rows)} rows")
    nlp = get_nlp()
    with out_path.open("a", encoding="utf-8") as out:
        for start in range(done, len(rows), CHUNK):
            chunk = rows[start:start + CHUNK]
            docs = nlp.pipe((row["abstract"] for row in chunk), batch_size=128)
            entities = [entities_from_doc(doc, row["keywords"]) for doc, row in zip(docs, chunk)]
            entries = lookup([name for found in entities for name, _ in found])
            for row, found in zip(chunk, entities):
                row = {**row, "wiki_context": build_context(found, entries),
                       "wiki_entities": [[name, label] for name, label in found]}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()  # a chunk is written only after all its lookups succeeded
            print(f"{split}: {min(start + CHUNK, len(rows))}/{len(rows)} rows, {len(load_cache())} cached lookups")


def stats(split, examples=10):
    rows = read_jsonl(DATA_DIR / f"{split}_wiki.jsonl")
    cache = load_cache()
    counts = Counter()
    for row in rows:
        counts["articles"] += 1
        counts["articles_with_entity"] += bool(row["wiki_entities"])
        counts["articles_with_context"] += bool(row["wiki_context"])
        for name, label in row["wiki_entities"]:
            counts["entities_found"] += 1
            entry = cache[name]
            outcome = "used" if accept(name, label, entry) else (
                "rejected_title_mismatch" if entry["status"] == "ok" else entry["status"])
            counts[f"lookup_{outcome}"] += 1
    words = [len(row["wiki_context"].split()) for row in rows if row["wiki_context"]]
    report = dict(counts)
    report["coverage"] = round(counts["articles_with_context"] / counts["articles"], 4)
    report["lookup_failure_rate"] = round(1 - counts["lookup_used"] / max(counts["entities_found"], 1), 4)
    report["mean_context_words"] = round(sum(words) / max(len(words), 1), 1)
    (DATA_DIR / f"{split}_wiki_stats.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n===== {split} stats\n" + json.dumps(report, indent=2))

    print(f"\n===== {examples} random {split} examples")
    for row in random.Random(0).sample(rows, min(examples, len(rows))):
        print(f"\nABSTRACT: {row['abstract']}\nHEADLINE: {row['headline']}")
        print(f"ENTITIES: {row['wiki_entities']}\nCONTEXT:  {row['wiki_context'] or '(none)'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["validation", "test", "train"])
    parser.add_argument("--stats-only", action="store_true")
    parser.add_argument("--train-sample", type=int, help="Only enrich the N training articles finetune.py uses.")
    args = parser.parse_args()
    for split in args.splits:
        if not args.stats_only:
            enrich(split, args.train_sample)
        stats(output_name(split, args.train_sample))


if __name__ == "__main__":
    main()
