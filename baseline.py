"""Run the abstract-only headline baseline on the validation split."""

import argparse
import json
import os
import random
from pathlib import Path
from statistics import mean, median

from bert_score import score
from dotenv import load_dotenv
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
SEED=50
VALIDATION_SIZE = 100

def load_checkpoint(loader, token, **kwargs):
    """Reuse the pinned files in the Hugging Face cache before contacting the Hub."""
    try:
        return loader.from_pretrained(MODEL, revision=REVISION, local_files_only=True, **kwargs)
    except OSError:
        return loader.from_pretrained(MODEL, revision=REVISION, token=token, **kwargs)


def headline_prompt(abstract):
    return (
        "Write one concise New York Times-style headline based on this abstract. "
        "Use ONLY facts in the abstract. Return just the headline.\n\n"
        f"{abstract}"
    )


def generate_headline(abstract, tokenizer, model):
    return generate_from_prompt(headline_prompt(abstract), tokenizer, model)


def generate_from_prompt(prompt, tokenizer, model):
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    headline = output[0, inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(headline, skip_special_tokens=True).strip()


def evaluate(rows):
    metrics = ["rouge1", "rouge2", "rougeL"]
    scorer = rouge_scorer.RougeScorer(metrics, use_stemmer=True)
    references = [row["reference"] for row in rows]
    predictions = [row["prediction"] for row in rows]
    pairs = list(zip(references, predictions))
    scores = [scorer.score(reference, prediction) for reference, prediction in pairs]
    _, _, bert_f1 = score(
        predictions,
        references,
        model_type="sentence-transformers/all-MiniLM-L6-v2",
        num_layers=6,
        device="cpu",
    )
    results = {metric: mean(row[metric].fmeasure for row in scores) for metric in metrics}
    results["bertscore_f1"] = bert_f1.mean().item()
    results["exact_match"] = mean(reference == prediction for reference, prediction in pairs)
    results["median_prediction_words"] = median(len(headline.split()) for headline in predictions)
    results["median_reference_words"] = median(len(headline.split()) for headline in references)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Use all validation articles.")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    load_dotenv(project_dir / ".env")
    token = os.getenv("HF_TOKEN")
    if not token:
        parser.error("Set HF_TOKEN in the project’s .env file.")

    data_dir = project_dir / "data"
    with (data_dir / "processed" / "validation.jsonl").open(encoding="utf-8") as source:
        articles = [json.loads(line) for line in source]
    if not args.full:
        articles = random.Random(SEED).sample(articles, VALIDATION_SIZE)

    tokenizer = load_checkpoint(AutoTokenizer, token)
    model = load_checkpoint(AutoModelForCausalLM, token, dtype="auto", device_map="auto")

    run = "validation" if args.full else "pilot"
    output_path = data_dir / f"baseline_qwen3.5_2b_{run}.jsonl"
    rows = []
    with output_path.open("w", encoding="utf-8", buffering=1) as output:
        for article in articles:
            row = {
                "id": article["id"],
                "abstract": article["abstract"],
                "reference": article["headline"],
                "prediction": generate_headline(article["abstract"], tokenizer, model),
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)

    print(f"Saved {len(rows)} predictions to {output_path}")
    for metric, value in evaluate(rows).items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()
