"""Generate diverse headline candidates, label them, and run an oracle check.

Examples:
    # Step 1: fast validation-only oracle check (100 articles, 8 candidates each)
    python generate_candidates.py --splits validation

    # Step 2: generate disjoint training + validation candidates for the reranker
    python generate_candidates.py --splits validation train --train-size 1500

    # Re-score existing candidates with hybrid (ROUGE-L + BERTScore) without regenerating
    python generate_candidates.py --splits validation train --oracle-only --target-metric hybrid

    # Use a Wikipedia-enriched split (from enrich_wiki.py) and custom adapter
    python generate_candidates.py --adapter data/lora_wiki/adapter --use-wiki --splits validation
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv

from reranker import (
    DEFAULT_EXCLUDE_TRAIN_SIZE,
    DEFAULT_NUM_CANDIDATES,
    MODEL,
    REVISION,
    SEED,
    VALID_TARGET_METRICS,
    VALIDATION_SIZE,
    build_generator_prompt,
    deduplicate_candidates,
    read_jsonl,
    sample_disjoint_train,
    score_candidates_batch,
    summarize_candidate_pool,
    write_jsonl,
)


def load_checkpoint(loader: Any, token: str | None, **kwargs: Any) -> Any:
    """Reuse pinned Hugging Face cache files before contacting the Hub."""
    try:
        return loader.from_pretrained(MODEL, revision=REVISION, local_files_only=True, **kwargs)
    except OSError:
        return loader.from_pretrained(MODEL, revision=REVISION, token=token, **kwargs)


def infer_exclude_train_size(adapter_path: str | None, project_dir: Path | None = None) -> int:
    """Read training_examples from the adapter's sibling metrics.json when available."""
    if not adapter_path or adapter_path.lower() == "none":
        return 0
    resolved = Path(adapter_path)
    if not resolved.is_absolute() and project_dir is not None:
        resolved = project_dir / resolved
    metrics_path = resolved.resolve().parent / "metrics.json"
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if "training_examples" in metrics:
                return int(metrics["training_examples"])
        except (ValueError, KeyError, OSError):
            pass
    return DEFAULT_EXCLUDE_TRAIN_SIZE


def _mean_sequence_logprobs(
    model: Any,
    sequences: torch.Tensor,
    scores: tuple[torch.Tensor, ...] | None,
    prompt_len: int,
    pad_token_id: int | None,
    eos_token_id: int | None,
) -> list[float | None]:
    """Compute mean generated-token log-probability for each returned sequence."""
    batch_size = sequences.shape[0]
    if not scores:
        return [None] * batch_size
    try:
        transition = model.compute_transition_scores(sequences, scores, normalize_logits=True)
    except Exception:
        return [None] * batch_size

    gen_tokens = sequences[:, prompt_len:]
    results: list[float | None] = []
    for row_idx in range(batch_size):
        row_tokens = gen_tokens[row_idx]
        row_scores = transition[row_idx]
        valid_vals: list[float] = []
        for tok, score_val in zip(row_tokens.tolist(), row_scores.tolist()):
            if pad_token_id is not None and tok == pad_token_id:
                break
            if torch.isfinite(torch.tensor(score_val)):
                valid_vals.append(float(score_val))
            if eos_token_id is not None and tok == eos_token_id:
                break
        results.append(sum(valid_vals) / len(valid_vals) if valid_vals else None)
    return results


@torch.inference_mode()
def generate_candidates_batch(
    prompts: list[str],
    tokenizer: Any,
    model: Any,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_new_tokens: int = 32,
    save_logprobs: bool = False,
) -> list[tuple[list[str], list[float | None]]]:
    """Generate 1 greedy + (num_candidates - 1) sampled headlines for a batch of prompts."""
    if not prompts:
        return []

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    if tokenizer.pad_token_id is None and pad_id is not None:
        tokenizer.pad_token_id = pad_id
    original_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"

    try:
        formatted = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=False,
            )
            for prompt in prompts
        ]
        inputs = tokenizer(
            formatted,
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(model.device)
    finally:
        tokenizer.padding_side = original_padding_side

    prompt_len = inputs["input_ids"].shape[-1]
    batch_size = len(prompts)

    # Candidate 0 for each article: deterministic greedy decoding
    greedy_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": pad_id,
    }
    if save_logprobs:
        greedy_kwargs.update({"return_dict_in_generate": True, "output_scores": True})

    greedy_out = model.generate(**inputs, **greedy_kwargs)
    greedy_seqs = greedy_out.sequences if save_logprobs else greedy_out
    greedy_texts = tokenizer.batch_decode(greedy_seqs[:, prompt_len:], skip_special_tokens=True)
    greedy_lps = (
        _mean_sequence_logprobs(model, greedy_seqs, greedy_out.scores, prompt_len, pad_id, eos_id)
        if save_logprobs
        else [None] * batch_size
    )

    num_sampled = max(0, num_candidates - 1)
    sampled_texts: list[str] = []
    sampled_lps: list[float | None] = []
    if num_sampled > 0:
        sampled_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "num_return_sequences": num_sampled,
            "pad_token_id": pad_id,
        }
        if save_logprobs:
            sampled_kwargs.update({"return_dict_in_generate": True, "output_scores": True})

        sampled_out = model.generate(**inputs, **sampled_kwargs)
        sampled_seqs = sampled_out.sequences if save_logprobs else sampled_out
        sampled_texts = tokenizer.batch_decode(
            sampled_seqs[:, prompt_len:], skip_special_tokens=True
        )
        sampled_lps = (
            _mean_sequence_logprobs(
                model, sampled_seqs, sampled_out.scores, prompt_len, pad_id, eos_id
            )
            if save_logprobs
            else [None] * (batch_size * num_sampled)
        )

    results: list[tuple[list[str], list[float | None]]] = []
    for i in range(batch_size):
        raw_cands = [greedy_texts[i]]
        raw_lps: list[float | None] = [greedy_lps[i]]
        if num_sampled > 0:
            start = i * num_sampled
            end = start + num_sampled
            raw_cands.extend(sampled_texts[start:end])
            raw_lps.extend(sampled_lps[start:end])
        results.append(deduplicate_candidates(raw_cands, raw_lps))
    return results


@torch.inference_mode()
def generate_candidates_for_article(
    prompt: str,
    tokenizer: Any,
    model: Any,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_new_tokens: int = 32,
    save_logprobs: bool = False,
) -> tuple[list[str], list[float | None]]:
    """Generate 1 greedy headline plus (num_candidates - 1) diverse sampled headlines."""
    return generate_candidates_batch(
        [prompt],
        tokenizer=tokenizer,
        model=model,
        num_candidates=num_candidates,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        save_logprobs=save_logprobs,
    )[0]


def select_split_articles(
    split: str,
    processed_dir: Path,
    use_wiki: bool,
    train_size: int,
    exclude_train_size: int,
    val_size: int | None,
    test_size: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    """Load and sample articles for a split without leaking LoRA training rows."""
    filename = f"{split}_wiki.jsonl" if use_wiki else f"{split}.jsonl"
    split_path = processed_dir / filename
    if not split_path.is_file():
        raise SystemExit(
            f"Missing split file {split_path}. Run preprocessing.ipynb"
            + (" and enrich_wiki.py" if use_wiki else "")
            + " first."
        )
    articles = read_jsonl(split_path)
    if split == "train":
        return sample_disjoint_train(
            articles, count=train_size, exclude_count=exclude_train_size, seed=seed
        )
    if split == "validation":
        if val_size is None or val_size >= len(articles):
            return articles
        return random.Random(seed).sample(articles, val_size)
    if split == "test":
        if test_size is None or test_size >= len(articles):
            return articles
        return random.Random(seed).sample(articles, test_size)
    raise ValueError(f"Unsupported split {split!r}; expected train, validation, or test.")


def generate_split_candidates(
    split: str,
    articles: list[dict[str, Any]],
    out_path: Path,
    tokenizer: Any,
    model: Any,
    use_keywords: bool,
    use_wiki: bool,
    num_candidates: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    seed: int,
    batch_size: int = 1,
    save_logprobs: bool = False,
) -> list[dict[str, Any]]:
    """Generate candidates for a split with batched inference and line-level resume support."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_jsonl(out_path) if out_path.is_file() else []
    done = len(existing)
    if done:
        if done > len(articles):
            raise SystemExit(
                f"{out_path} already has {done} rows, which exceeds requested split size {len(articles)}. "
                "Delete the file or use a different --output-dir."
            )
        expected_ids = [article["id"] for article in articles[:done]]
        existing_ids = [row["id"] for row in existing]
        if existing_ids != expected_ids:
            raise SystemExit(
                f"Existing rows in {out_path} do not match the current split/seed ordering. "
                "Delete the file or choose a different --output-dir."
            )
        print(f"[{split}] Resuming after {done}/{len(articles)} articles in {out_path}")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    rows = list(existing)
    start_time = time.perf_counter()
    step_batch = max(1, batch_size)
    with out_path.open("a", encoding="utf-8", buffering=1) as output:
        for batch_start in range(done, len(articles), step_batch):
            batch_articles = articles[batch_start : batch_start + step_batch]
            prompts = [
                build_generator_prompt(article, use_keywords=use_keywords, use_wiki=use_wiki)
                for article in batch_articles
            ]
            batch_results = generate_candidates_batch(
                prompts=prompts,
                tokenizer=tokenizer,
                model=model,
                num_candidates=num_candidates,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                save_logprobs=save_logprobs,
            )
            for article, (candidates, logprobs) in zip(batch_articles, batch_results):
                row: dict[str, Any] = {
                    "id": article["id"],
                    "abstract": article["abstract"],
                    "keywords": article.get("keywords", []),
                    "category": article.get("category"),
                    "reference": article["headline"],
                    "candidates": candidates,
                    "candidate_logprobs": logprobs,
                }
                if use_wiki:
                    row["wiki_context"] = article.get("wiki_context", "")
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)

            finished = min(batch_start + len(batch_articles), len(articles))
            completed_now = finished - done
            sec_per_item = (time.perf_counter() - start_time) / max(completed_now, 1)
            remaining_min = sec_per_item * (len(articles) - finished) / 60.0
            mean_unique = sum(len(c) for c, _ in batch_results) / len(batch_results)
            print(
                f"[{split}] Generated {finished}/{len(articles)} articles "
                f"({sec_per_item:.2f}s/art, ETA {remaining_min:.1f}m, "
                f"batch avg unique: {mean_unique:.1f}/{num_candidates})"
            )
    return rows


def print_oracle_summary(split: str, summary: dict[str, Any]) -> None:
    """Print a readable Greedy vs. Random vs. Oracle summary table."""
    print(f"\n===== {split} candidate pool & oracle check ({summary['articles']} articles) =====")
    print(
        f"Mean unique candidates: {summary['mean_unique_candidates']:.2f} "
        f"(min {summary['min_unique_candidates']}), "
        f"oracle > greedy on {summary['oracle_beats_greedy_rate']:.1%} of articles"
    )
    header = f"{'Strategy':<18} {'ROUGE-1':>8} {'ROUGE-2':>8} {'ROUGE-L':>8} {'BERTScore':>10} {'Exact':>7} {'MedLen':>7}"
    print(header)
    print("-" * len(header))
    for label, key in (
        ("Greedy (cand 0)", "greedy"),
        ("Random candidate", "random_candidate"),
        ("Oracle best-of-K", "oracle"),
    ):
        m = summary[key]
        bert = f"{m['bertscore_f1']:.4f}" if "bertscore_f1" in m else "     n/a"
        print(
            f"{label:<18} {m['rouge1']:8.4f} {m['rouge2']:8.4f} {m['rougeL']:8.4f} "
            f"{bert:>10} {m['exact_match']:7.4f} {m['median_prediction_words']:7.1f}"
        )
    hr = summary["oracle_headroom"]
    hr_parts = [f"{k}: +{v:.4f}" for k, v in hr.items()]
    print("Oracle headroom over greedy -> " + ", ".join(hr_parts))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["validation", "train"],
        choices=["train", "validation", "test"],
        help="Splits to generate/score (default: validation first for a fast oracle check, then train).",
    )
    parser.add_argument(
        "--adapter",
        default="data/lora_keywords/adapter",
        help="Path to LoRA adapter directory, or 'none' for the base model.",
    )
    parser.add_argument("--output-dir", default="data/reranker", help="Directory for candidate & oracle files.")
    parser.add_argument("--num-candidates", "-k", type=int, default=DEFAULT_NUM_CANDIDATES)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Articles generated in parallel (default: 16 on >=30GB GPU, 8 on smaller GPU, 1 on CPU).",
    )
    parser.add_argument(
        "--save-logprobs",
        action="store_true",
        help="Also compute per-candidate mean log-probs (uses extra VRAM during batched generation).",
    )
    parser.add_argument("--train-size", type=int, default=1500, help="Disjoint training articles to sample.")
    parser.add_argument(
        "--exclude-train-size",
        type=int,
        default=None,
        help="Number of LoRA training articles to exclude (default: inferred from adapter metrics.json or 1024).",
    )
    parser.add_argument("--val-size", type=int, default=VALIDATION_SIZE, help="Validation articles to sample.")
    parser.add_argument("--full-validation", action="store_true", help="Use all validation articles.")
    parser.add_argument("--test-size", type=int, default=None, help="Optional subset size for test split.")
    parser.add_argument("--no-keywords", action="store_true", help="Use abstract-only prompt (no keywords).")
    parser.add_argument("--use-wiki", action="store_true", help="Read *_wiki.jsonl and include wiki_context.")
    parser.add_argument(
        "--target-metric",
        default="rougeL",
        choices=VALID_TARGET_METRICS,
        help="Candidate labeling & oracle selection metric.",
    )
    parser.add_argument(
        "--skip-bertscore",
        action="store_true",
        help="Skip per-candidate BERTScore computation during labeling (faster; ROUGE only).",
    )
    parser.add_argument(
        "--bert-device",
        default=None,
        help="Device for BERTScore ('cuda' or 'cpu'; default: cuda if available else cpu).",
    )
    parser.add_argument(
        "--oracle-only",
        action="store_true",
        help="Do not load the LLM; re-score existing *_candidates.jsonl and print oracle stats.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    load_dotenv(project_dir / ".env")
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = project_dir / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = project_dir / "data" / "processed"

    use_keywords = not args.no_keywords
    exclude_train_size = (
        args.exclude_train_size
        if args.exclude_train_size is not None
        else infer_exclude_train_size(args.adapter, project_dir=project_dir)
    )
    val_size = None if args.full_validation else args.val_size

    tokenizer = None
    model = None
    batch_size = args.batch_size
    if not args.oracle_only:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        token = os.getenv("HF_TOKEN")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            major, _ = torch.cuda.get_device_capability()
            dtype = torch.bfloat16 if major >= 8 else torch.float16
            if batch_size is None:
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                batch_size = 16 if vram_gb >= 30 else 8
        else:
            dtype = torch.float32
            if batch_size is None:
                batch_size = 1
        tokenizer = load_checkpoint(AutoTokenizer, token)
        base = load_checkpoint(AutoModelForCausalLM, token, dtype=dtype).to(device)
        if args.adapter and args.adapter.lower() != "none":
            adapter_dir = Path(args.adapter)
            if not adapter_dir.is_absolute():
                adapter_dir = project_dir / adapter_dir
            if not (adapter_dir / "adapter_model.safetensors").is_file():
                raise SystemExit(f"LoRA adapter not found at {adapter_dir}.")
            model = PeftModel.from_pretrained(base, adapter_dir).eval()
            print(
                f"Loaded LoRA generator from {adapter_dir} on {device} "
                f"({dtype}, batch_size={batch_size}, max_new_tokens={args.max_new_tokens})"
            )
        else:
            model = base.eval()
            print(
                f"Loaded base generator {MODEL} on {device} "
                f"({dtype}, batch_size={batch_size}, max_new_tokens={args.max_new_tokens})"
            )

    bert_device = args.bert_device or ("cuda" if torch.cuda.is_available() else "cpu")

    for split in args.splits:
        cand_path = output_dir / f"{split}_candidates.jsonl"
        scored_path = output_dir / f"{split}_scored.jsonl"
        oracle_path = output_dir / f"{split}_oracle.json"

        if args.oracle_only:
            if not cand_path.is_file():
                raise SystemExit(f"Cannot run --oracle-only: missing {cand_path}")
            rows = read_jsonl(cand_path)
        else:
            articles = select_split_articles(
                split=split,
                processed_dir=processed_dir,
                use_wiki=args.use_wiki,
                train_size=args.train_size,
                exclude_train_size=exclude_train_size,
                val_size=val_size,
                test_size=args.test_size,
                seed=args.seed,
            )
            rows = generate_split_candidates(
                split=split,
                articles=articles,
                out_path=cand_path,
                tokenizer=tokenizer,
                model=model,
                use_keywords=use_keywords,
                use_wiki=args.use_wiki,
                num_candidates=args.num_candidates,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
                batch_size=batch_size or 1,
                save_logprobs=args.save_logprobs,
            )

        print(f"[{split}] Scoring {sum(len(r['candidates']) for r in rows)} candidates ({args.target_metric})...")
        scored_rows = score_candidates_batch(
            rows,
            target_metric=args.target_metric,
            compute_bertscore=not args.skip_bertscore,
            bert_device=bert_device,
        )
        write_jsonl(scored_path, scored_rows)

        summary = summarize_candidate_pool(
            scored_rows, target_metric=args.target_metric, seed=args.seed
        )
        summary["generator"] = {
            "model": MODEL,
            "revision": REVISION,
            "adapter": args.adapter,
            "use_keywords": use_keywords,
            "use_wiki": args.use_wiki,
            "num_candidates": args.num_candidates,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "exclude_train_size": exclude_train_size if split == "train" else None,
            "seed": args.seed,
        }
        oracle_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print_oracle_summary(split, summary)
        print(f"[{split}] Saved scored candidates to {scored_path} and oracle report to {oracle_path}")


if __name__ == "__main__":
    main()
