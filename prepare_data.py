"""Reproduce preprocessing.ipynb using pinned Kaggle dataset version 1."""
import ast
import hashlib
import json
from pathlib import Path

import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent


def main():
    dataset = Path(kagglehub.dataset_download("brendanmiles/nyt-news-dataset-20082021/versions/1"))
    source = dataset / "NYT_Dataset.csv"
    columns = ["id", "abstract", "headline", "category", "keywords", "date"]
    articles = pd.read_csv(source, keep_default_na=False).rename(
        columns={"ID": "id", "title": "headline", "topic": "category", "Date": "date"}
    )[columns]
    for column in ("id", "abstract", "headline", "category", "date"):
        articles[column] = articles[column].str.replace(r"\s+", " ", regex=True).str.strip()
    articles["abstract_key"] = articles["abstract"].str.casefold()
    articles["headline_key"] = articles["headline"].str.casefold()
    placeholders = {"video", "no summary", "tk", "tktktktktk", ".", "the"}
    has_text = articles[["id", "abstract", "headline"]].ne("").all(axis=1)
    articles = articles.loc[has_text & ~articles["abstract_key"].isin(placeholders)].copy()
    articles = articles.drop_duplicates("id").drop_duplicates(["abstract_key", "headline_key"])
    articles["keywords"] = articles["keywords"].map(ast.literal_eval)
    articles[["category", "date"]] = articles[["category", "date"]].replace("", None)
    train, held_out = train_test_split(articles["abstract_key"].unique().tolist(),
                                     test_size=0.10, random_state=42)
    validation, test = train_test_split(held_out, test_size=0.50, random_state=42)
    keys = {"train": train, "validation": validation, "test": test}
    splits = {name: articles.loc[articles["abstract_key"].isin(group), columns]
              for name, group in keys.items()}
    counts = {name: len(frame) for name, frame in splits.items()}
    expected = {"train": 94423, "validation": 5269, "test": 5301}
    if counts != expected:
        raise ValueError(f"Dataset differs from notebook: {counts} != {expected}")
    saved = [json.loads(line) for line in
             (ROOT / "data/lora_keywords/predictions.jsonl").read_text().splitlines()]
    by_id = splits["validation"].set_index("id")
    for row in saved:
        actual = by_id.loc[row["id"]]
        if (actual["abstract"], actual["headline"], actual["keywords"]) != (
                row["abstract"], row["reference"], row["keywords"]):
            raise ValueError(f"Saved validation example mismatch: {row['id']}")
    output = ROOT / "data/processed"
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        target = output / f"{name}.jsonl"
        content = frame.to_json(orient="records", lines=True, force_ascii=False)
        if target.exists() and target.read_text() != content:
            raise ValueError(f"Refusing to overwrite different data: {target}")
        target.write_text(content, encoding="utf-8")
    report = {"dataset": "brendanmiles/nyt-news-dataset-20082021/versions/1",
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "counts": counts, "split_random_state": 42,
              "matched_saved_validation_examples": len(saved)}
    (output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
