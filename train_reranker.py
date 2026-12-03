"""Train and evaluate a cross-encoder headline reranker on scored candidate pools.

Examples:
    # Train DeBERTa-v3-small with ListNet loss on ROUGE-L labels and evaluate on validation
    python train_reranker.py

    # Train on hybrid (50% ROUGE-L + 50% BERTScore) with pairwise margin loss
    python train_reranker.py --target-metric hybrid --loss pairwise

    # Evaluate an already-trained reranker on the held-out test candidate pool
    python train_reranker.py --evaluate-only --eval-split test
"""

from __future__ import annotations

import argparse
import json
import math
import random
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import torch
from transformers import (
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
    set_seed,
)

from reranker import (
    DEFAULT_BACKBONE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_TEMPERATURE,
    HeadlineReranker,
    SEED,
    VALID_TARGET_METRICS,
    compute_target_score,
    evaluate_from_precomputed_scores,
    evaluate_predictions,
    format_reranker_source,
    listnet_loss,
    load_tokenizer,
    oracle_indices,
    pairwise_margin_loss,
    read_jsonl,
    write_jsonl,
)


def _installed_versions() -> dict[str, str]:
    packages = ("torch", "transformers", "peft", "bert-score", "rouge-score", "sentencepiece")
    found: dict[str, str] = {}
    for pkg in packages:
        try:
            found[pkg] = version(pkg)
        except PackageNotFoundError:
            continue
    return found


def _selection_score(metrics: dict[str, float], target_metric: str) -> float:
    if target_metric == "rougeL":
        return float(metrics["rougeL"])
    if target_metric == "rouge_avg":
        return float((metrics["rouge1"] + metrics["rouge2"] + metrics["rougeL"]) / 3.0)
    if target_metric == "bertscore_f1":
        return float(metrics["bertscore_f1"])
    return float(0.5 * metrics["rougeL"] + 0.5 * metrics["bertscore_f1"])


def score_split(
    model: torch.nn.Module,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    device: torch.device,
    max_length: int = DEFAULT_MAX_LENGTH,
    use_keywords: bool = True,
    use_wiki: bool = False,
    batch_size: int = 32,
) -> list[list[float]]:
    """Run the reranker over all candidates in every row and return raw scores."""
    reranker = HeadlineReranker(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=max_length,
        use_keywords=use_keywords,
        use_wiki=use_wiki,
    )
    all_scores: list[list[float]] = []
    for row in rows:
        source_text = format_reranker_source(row, use_keywords=use_keywords, use_wiki=use_wiki)
        all_scores.append(
            reranker.score_candidates(source_text, row["candidates"], batch_size=batch_size)
        )
    return all_scores


def build_eval_report(
    rows: Sequence[dict[str, Any]],
    reranker_scores: Sequence[Sequence[float]],
    target_metric: str = "rougeL",
    seed: int = SEED,
    compute_missing_bertscore: bool = False,
    bert_device: str = "cpu",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare Greedy, Random, Reranked, and Oracle selections on scored rows."""
    rng = random.Random(seed)
    greedy_idx = [0 for _ in rows]
    random_idx = [rng.randrange(len(row["candidates"])) for row in rows]
    reranked_idx = [
        max(range(len(scores)), key=lambda i: scores[i]) for scores in reranker_scores
    ]
    oracle_idx = oracle_indices(rows, target_metric=target_metric)

    strategies = {
        "greedy": greedy_idx,
        "random_candidate": random_idx,
        "reranked": reranked_idx,
        "oracle": oracle_idx,
    }
    results: dict[str, dict[str, float]] = {}
    for name, indices in strategies.items():
        metrics = evaluate_from_precomputed_scores(rows, indices)
        if compute_missing_bertscore and "bertscore_f1" not in metrics:
            pairs = [
                {"reference": row["reference"], "prediction": row["candidates"][idx]}
                for row, idx in zip(rows, indices)
            ]
            metrics = evaluate_predictions(pairs, compute_bertscore=True, bert_device=bert_device)
        results[name] = metrics

    delta_vs_greedy: dict[str, float] = {}
    headroom_captured: dict[str, float | None] = {}
    for key in ("rouge1", "rouge2", "rougeL", "bertscore_f1"):
        if key not in results["reranked"] or key not in results["greedy"]:
            continue
        gain = float(results["reranked"][key] - results["greedy"][key])
        delta_vs_greedy[key] = gain
        oracle_gap = float(results["oracle"][key] - results["greedy"][key])
        headroom_captured[key] = (gain / oracle_gap) if oracle_gap > 1e-9 else None

    reranker_wins = 0
    greedy_wins = 0
    ties = 0
    picked_greedy = 0
    prediction_rows: list[dict[str, Any]] = []

    for row, scores, r_idx, o_idx in zip(rows, reranker_scores, reranked_idx, oracle_idx):
        cand_targets = [
            compute_target_score(entry, target_metric) for entry in row["candidate_scores"]
        ]
        greedy_target = cand_targets[0]
        reranked_target = cand_targets[r_idx]
        if r_idx == 0:
            picked_greedy += 1
        if reranked_target > greedy_target + 1e-9:
            reranker_wins += 1
        elif greedy_target > reranked_target + 1e-9:
            greedy_wins += 1
        else:
            ties += 1

        prediction_rows.append(
            {
                "id": row["id"],
                "reference": row["reference"],
                "greedy": row["candidates"][0],
                "reranked": row["candidates"][r_idx],
                "oracle": row["candidates"][o_idx],
                "reranked_index": r_idx,
                "oracle_index": o_idx,
                "num_candidates": len(row["candidates"]),
                "reranker_scores": [round(float(s), 6) for s in scores],
                "candidate_target_scores": [round(float(t), 6) for t in cand_targets],
            }
        )

    report = {
        "articles": len(rows),
        "target_metric": target_metric,
        "selected_greedy_rate": float(picked_greedy / max(len(rows), 1)),
        "vs_greedy_counts": {
            "reranker_wins": reranker_wins,
            "ties": ties,
            "greedy_wins": greedy_wins,
        },
        **results,
        "delta_vs_greedy": delta_vs_greedy,
        "headroom_captured": headroom_captured,
    }
    return report, prediction_rows


def train_reranker(
    model: torch.nn.Module,
    tokenizer: Any,
    train_rows: Sequence[dict[str, Any]],
    val_rows: Sequence[dict[str, Any]],
    checkpoint_dir: Path,
    *,
    target_metric: str = "rougeL",
    loss_type: str = "listnet",
    temperature: float = DEFAULT_TEMPERATURE,
    margin: float = 0.1,
    min_diff: float = 0.02,
    epochs: int = 4,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    articles_per_batch: int = 1,
    grad_accum: int = 4,
    max_length: int = DEFAULT_MAX_LENGTH,
    use_keywords: bool = True,
    use_wiki: bool = False,
    seed: int = SEED,
    device: torch.device | None = None,
    backbone_name: str = DEFAULT_BACKBONE,
) -> tuple[Path, list[dict[str, Any]]]:
    """Fine-tune a cross-encoder reranker and save the best validation checkpoint."""
    set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Filter out degenerate articles with < 2 unique candidates.
    trainable_rows = [row for row in train_rows if len(row["candidates"]) >= 2]
    if not trainable_rows:
        raise ValueError("No training rows have at least 2 unique candidates.")

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    grouped_params = [
        {
            "params": [
                p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=lr)
    batch_articles = max(1, articles_per_batch)
    batches_per_epoch = max(1, math.ceil(len(trainable_rows) / batch_articles))
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / grad_accum))
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    use_autocast = device.type == "cuda"
    has_native_bf16 = use_autocast and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_autocast and amp_dtype == torch.float16))

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_score = -1.0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(trainable_rows)))
        random.Random(seed + epoch).shuffle(order)

        optimizer.zero_grad(set_to_none=True)
        epoch_losses: list[float] = []
        accum_counter = 0
        processed_articles = 0
        next_log_at = 300

        for batch_start in range(0, len(order), batch_articles):
            batch_indices = order[batch_start : batch_start + batch_articles]
            batch_rows = [trainable_rows[idx] for idx in batch_indices]

            flat_sources: list[str] = []
            flat_cands: list[str] = []
            counts: list[int] = []
            batch_targets: list[torch.Tensor] = []

            for row in batch_rows:
                cands = row["candidates"]
                src = format_reranker_source(row, use_keywords=use_keywords, use_wiki=use_wiki)
                flat_sources.extend([src] * len(cands))
                flat_cands.extend(cands)
                counts.append(len(cands))
                batch_targets.append(
                    torch.tensor(
                        [compute_target_score(entry, target_metric) for entry in row["candidate_scores"]],
                        dtype=torch.float32,
                        device=device,
                    )
                )

            encoded = tokenizer(
                flat_sources,
                flat_cands,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
                all_logits = model(**encoded).logits.squeeze(-1).float()
                split_logits = torch.split(all_logits, counts)
                per_article_losses = []
                for art_logits, art_targets in zip(split_logits, batch_targets):
                    if loss_type == "listnet":
                        per_article_losses.append(
                            listnet_loss(art_logits, art_targets, temperature=temperature)
                        )
                    elif loss_type == "pairwise":
                        per_article_losses.append(
                            pairwise_margin_loss(
                                art_logits, art_targets, margin=margin, min_diff=min_diff
                            )
                        )
                    else:
                        raise ValueError(f"Unknown loss_type {loss_type!r}.")
                loss = torch.stack(per_article_losses).mean()

            scaled_loss = loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            epoch_losses.extend(float(l.detach().item()) for l in per_article_losses)
            accum_counter += 1
            processed_articles += len(batch_rows)
            is_last_batch = batch_start + batch_articles >= len(order)

            if accum_counter == grad_accum or is_last_batch:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_counter = 0

            if processed_articles >= next_log_at or is_last_batch:
                recent = mean(epoch_losses[-200:])
                print(
                    f"Epoch {epoch}/{epochs} | articles {processed_articles}/{len(order)} | "
                    f"recent loss {recent:.4f}"
                )
                while next_log_at <= processed_articles:
                    next_log_at += 300

        # Validation pass after each epoch
        val_scores = score_split(
            model,
            tokenizer,
            val_rows,
            device=device,
            max_length=max_length,
            use_keywords=use_keywords,
            use_wiki=use_wiki,
        )
        val_selected = [max(range(len(s)), key=lambda i: s[i]) for s in val_scores]
        val_metrics = evaluate_from_precomputed_scores(val_rows, val_selected)
        sel_score = _selection_score(val_metrics, target_metric)
        mean_loss = float(mean(epoch_losses))

        epoch_record = {
            "epoch": epoch,
            "train_loss": mean_loss,
            "val_selection_score": sel_score,
            "val_rouge1": val_metrics["rouge1"],
            "val_rouge2": val_metrics["rouge2"],
            "val_rougeL": val_metrics["rougeL"],
            **(
                {"val_bertscore_f1": val_metrics["bertscore_f1"]}
                if "bertscore_f1" in val_metrics
                else {}
            ),
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch}/{epochs} done | train_loss={mean_loss:.4f} | "
            f"val_rougeL={val_metrics['rougeL']:.4f} | val_{target_metric}={sel_score:.4f}"
        )

        if sel_score > best_val_score:
            best_val_score = sel_score
            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            meta = {
                "backbone": backbone_name,
                "target_metric": target_metric,
                "loss": loss_type,
                "temperature": temperature,
                "max_length": max_length,
                "use_keywords": use_keywords,
                "use_wiki": use_wiki,
                "best_epoch": epoch,
                "best_val_selection_score": best_val_score,
                "seed": seed,
            }
            (checkpoint_dir / "reranker_meta.json").write_text(
                json.dumps(meta, indent=2) + "\n", encoding="utf-8"
            )
            print(f"  -> New best checkpoint saved to {checkpoint_dir} ({target_metric}={sel_score:.4f})")

    return checkpoint_dir, history


def print_comparison_table(split: str, report: dict[str, Any]) -> None:
    """Print the 4-way evaluation table: Greedy vs Random vs Reranked vs Oracle."""
    print(f"\n===== Reranker evaluation on {split} ({report['articles']} articles) =====")
    header = f"{'Strategy':<18} {'ROUGE-1':>8} {'ROUGE-2':>8} {'ROUGE-L':>8} {'BERTScore':>10} {'Exact':>7} {'MedLen':>7}"
    print(header)
    print("-" * len(header))
    for label, key in (
        ("Greedy (cand 0)", "greedy"),
        ("Random candidate", "random_candidate"),
        ("Reranked top-1", "reranked"),
        ("Oracle best-of-K", "oracle"),
    ):
        m = report[key]
        bert = f"{m['bertscore_f1']:.4f}" if "bertscore_f1" in m else "     n/a"
        print(
            f"{label:<18} {m['rouge1']:8.4f} {m['rouge2']:8.4f} {m['rougeL']:8.4f} "
            f"{bert:>10} {m['exact_match']:7.4f} {m['median_prediction_words']:7.1f}"
        )

    deltas = [f"{k}: {v:+.4f}" for k, v in report["delta_vs_greedy"].items()]
    print("Reranker delta vs greedy -> " + ", ".join(deltas))
    cap = [
        f"{k}: {v:.1%}"
        for k, v in report["headroom_captured"].items()
        if v is not None
    ]
    if cap:
        print("Oracle headroom captured -> " + ", ".join(cap))
    counts = report["vs_greedy_counts"]
    print(
        f"Article outcomes vs greedy -> wins: {counts['reranker_wins']}, "
        f"ties: {counts['ties']}, losses: {counts['greedy_wins']} "
        f"(picked greedy: {report['selected_greedy_rate']:.1%})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", default="data/reranker", help="Directory containing *_scored.jsonl.")
    parser.add_argument("--output-dir", default="data/reranker/model", help="Directory for checkpoint and metrics.")
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE, help="Hugging Face cross-encoder backbone.")
    parser.add_argument(
        "--target-metric",
        default=None,
        choices=VALID_TARGET_METRICS,
        help="Ranking target metric (default: rougeL for training, or inferred from checkpoint metadata for --evaluate-only).",
    )
    parser.add_argument("--loss", default="listnet", choices=["listnet", "pairwise"])
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="ListNet softmax temperature.")
    parser.add_argument("--margin", type=float, default=0.1, help="Pairwise ranking margin.")
    parser.add_argument("--min-diff", type=float, default=0.02, help="Min target gap for pairwise loss.")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument(
        "--articles-per-batch",
        type=int,
        default=4,
        help="Articles scored together in one forward/backward pass (4 articles = ~32 pairs).",
    )
    parser.add_argument("--grad-accum", type=int, default=1, help="Batches accumulated per optimizer step.")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--no-keywords", action="store_true", help="Exclude keywords from reranker source text.")
    parser.add_argument("--use-wiki", action="store_true", help="Include wiki_context in reranker source text.")
    parser.add_argument("--eval-split", default="validation", choices=["validation", "test"])
    parser.add_argument("--evaluate-only", action="store_true", help="Evaluate saved checkpoint without training.")
    parser.add_argument(
        "--compute-bertscore",
        action="store_true",
        help="Compute BERTScore on selected predictions if candidates were scored with --skip-bertscore.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = project_dir / data_dir
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = project_dir / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoint"

    eval_path = data_dir / f"{args.eval_split}_scored.jsonl"
    if not eval_path.is_file():
        raise SystemExit(
            f"Missing scored split {eval_path}. Run `python generate_candidates.py --splits {args.eval_split}` first."
        )
    eval_rows = read_jsonl(eval_path)
    use_keywords = not args.no_keywords
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    history: list[dict[str, Any]] = []
    train_count: int | None = None

    if args.evaluate_only:
        if not checkpoint_dir.is_dir():
            raise SystemExit(f"Saved reranker checkpoint not found at {checkpoint_dir}.")
        meta_path = checkpoint_dir / "reranker_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            use_keywords = meta.get("use_keywords", use_keywords)
            args.use_wiki = meta.get("use_wiki", args.use_wiki)
            args.max_length = meta.get("max_length", args.max_length)
            args.backbone = meta.get("backbone", args.backbone)
            if args.target_metric is None:
                args.target_metric = meta.get("target_metric", "rougeL")
        if args.target_metric is None:
            args.target_metric = "rougeL"
    else:
        if args.target_metric is None:
            args.target_metric = "rougeL"
        train_path = data_dir / "train_scored.jsonl"
        if not train_path.is_file():
            raise SystemExit(
                f"Missing scored training split {train_path}. "
                "Run `python generate_candidates.py --splits validation train` first."
            )
        train_rows = read_jsonl(train_path)
        train_count = len(train_rows)

        set_seed(args.seed)
        tokenizer = load_tokenizer(args.backbone)
        model = AutoModelForSequenceClassification.from_pretrained(args.backbone, num_labels=1)
        print(
            f"Training cross-encoder {args.backbone} on {train_count} articles "
            f"(loss={args.loss}, target={args.target_metric}, device={device})"
        )
        checkpoint_dir, history = train_reranker(
            model=model,
            tokenizer=tokenizer,
            train_rows=train_rows,
            val_rows=eval_rows,
            checkpoint_dir=checkpoint_dir,
            target_metric=args.target_metric,
            loss_type=args.loss,
            temperature=args.temperature,
            margin=args.margin,
            min_diff=args.min_diff,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            articles_per_batch=args.articles_per_batch,
            grad_accum=args.grad_accum,
            max_length=args.max_length,
            use_keywords=use_keywords,
            use_wiki=args.use_wiki,
            seed=args.seed,
            device=device,
            backbone_name=args.backbone,
        )

    # Reload best saved checkpoint and run final evaluation
    best_tokenizer = load_tokenizer(checkpoint_dir)
    best_model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(device).eval()
    eval_scores = score_split(
        best_model,
        best_tokenizer,
        eval_rows,
        device=device,
        max_length=args.max_length,
        use_keywords=use_keywords,
        use_wiki=args.use_wiki,
        batch_size=args.eval_batch_size,
    )
    report, prediction_rows = build_eval_report(
        eval_rows,
        eval_scores,
        target_metric=args.target_metric,
        seed=args.seed,
        compute_missing_bertscore=args.compute_bertscore,
        bert_device="cuda" if device.type == "cuda" else "cpu",
    )
    report.update(
        {
            "split": args.eval_split,
            "backbone": args.backbone,
            "loss": args.loss,
            "temperature": args.temperature if args.loss == "listnet" else None,
            "max_length": args.max_length,
            "use_keywords": use_keywords,
            "use_wiki": args.use_wiki,
            "seed": args.seed,
            "device": str(device),
            "versions": _installed_versions(),
        }
    )
    if train_count is not None:
        report["training_articles"] = train_count
        report["epochs"] = args.epochs
        report["lr"] = args.lr
        report["articles_per_batch"] = args.articles_per_batch
        report["grad_accum"] = args.grad_accum
        report["epoch_history"] = history

    preds_path = output_dir / f"{args.eval_split}_predictions.jsonl"
    metrics_path = output_dir / f"{args.eval_split}_metrics.json"
    write_jsonl(preds_path, prediction_rows)
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print_comparison_table(args.eval_split, report)
    print(f"\nSaved predictions to {preds_path}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
