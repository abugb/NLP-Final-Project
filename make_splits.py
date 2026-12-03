"""Download the NYT dataset and write data/processed/{train,validation,test}.jsonl.

Same cleaning and 90/5/5 split as preprocessing.ipynb, for machines without Jupyter (e.g. a cluster).
"""

import ast
from pathlib import Path

import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split

COLUMNS = ["id", "abstract", "headline", "category", "keywords", "date"]
PLACEHOLDERS = {"video", "no summary", "tk", "tktktktktk", ".", "the"}


def main():
    output_dir = Path(__file__).resolve().parent / "data" / "processed"
    if all((output_dir / f"{split}.jsonl").is_file() for split in ("train", "validation", "test")):
        print(f"Splits already exist in {output_dir}")
        return
    dataset_dir = Path(kagglehub.dataset_download("brendanmiles/nyt-news-dataset-20082021/versions/1"))
    articles = pd.read_csv(dataset_dir / "NYT_Dataset.csv", keep_default_na=False).rename(
        columns={"ID": "id", "title": "headline", "topic": "category", "Date": "date"}
    )[COLUMNS]

    for column in ("id", "abstract", "headline", "category", "date"):
        articles[column] = articles[column].str.replace(r"\s+", " ", regex=True).str.strip()

    articles["abstract_key"] = articles["abstract"].str.casefold()
    articles["headline_key"] = articles["headline"].str.casefold()
    has_text = articles[["id", "abstract", "headline"]].ne("").all(axis=1)
    articles = articles.loc[has_text & ~articles["abstract_key"].isin(PLACEHOLDERS)].copy()
    articles = articles.drop_duplicates("id").drop_duplicates(["abstract_key", "headline_key"])
    articles["keywords"] = articles["keywords"].map(ast.literal_eval)
    articles[["category", "date"]] = articles[["category", "date"]].replace("", None)

    abstracts = articles["abstract_key"].unique().tolist()
    train_keys, held_out_keys = train_test_split(abstracts, test_size=0.10, random_state=42)
    validation_keys, test_keys = train_test_split(held_out_keys, test_size=0.50, random_state=42)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, keys in {"train": train_keys, "validation": validation_keys, "test": test_keys}.items():
        split = articles.loc[articles["abstract_key"].isin(keys), COLUMNS]
        split.to_json(output_dir / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
        print(f"{name}: {len(split)} rows")


if __name__ == "__main__":
    main()
