"""Shared utilities, loss functions, scoring, and inference for the headline reranker."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from statistics import mean, median
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.nn.functional as F

MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
SEED = 50
VALIDATION_SIZE = 100
DEFAULT_EXCLUDE_TRAIN_SIZE = 1024

DEFAULT_BACKBONE = "answerdotai/ModernBERT-base"
DEFAULT_MAX_LENGTH = 320
DEFAULT_TEMPERATURE = 0.05
DEFAULT_NUM_CANDIDATES = 8
VALID_TARGET_METRICS = ("rougeL", "rouge_avg", "bertscore_f1", "hybrid")


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load a UTF-8 JSONL file into a list of dicts."""
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path: Path | str, rows: Iterable[dict[str, Any]]) -> None:
    """Write an iterable of dicts to a UTF-8 JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", buffering=1) as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_headline(text: str) -> str:
    """Normalize a generated headline to a single stripped line."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    headline = re.sub(r"\s+", " ", lines[0]).strip()
    if len(headline) >= 2 and headline[0] == headline[-1] and headline[0] in {'"', "'"}:
        headline = headline[1:-1].strip()
    return headline


def deduplicate_candidates(
    candidates: Sequence[str],
    logprobs: Sequence[float | None] | None = None,
) -> tuple[list[str], list[float | None]]:
    """Clean and case-insensitively deduplicate candidates, keeping candidate 0 first."""
    seen: set[str] = set()
    unique_texts: list[str] = []
    unique_logprobs: list[float | None] = []
    lp_iter = logprobs if logprobs is not None else [None] * len(candidates)

    for idx, (text, lp) in enumerate(zip(candidates, lp_iter)):
        cleaned = clean_headline(text)
        if idx > 0 and not cleaned:
            continue
        key = cleaned.casefold()
        if idx > 0 and key in seen:
            continue
        seen.add(key)
        unique_texts.append(cleaned)
        unique_logprobs.append(lp)

    return unique_texts, unique_logprobs


def build_generator_prompt(
    article: dict[str, Any],
    use_keywords: bool = True,
    use_wiki: bool = False,
) -> str:
    """Build the headline generation prompt matching baseline.py / finetune_context.py."""
    wiki_context = article.get("wiki_context", "") if use_wiki else ""
    background = f"\n{wiki_context}" if wiki_context else ""

    if not use_keywords:
        if not background:
            return (
                "Write one concise New York Times-style headline based on this abstract. "
                "Use ONLY facts in the abstract. Return just the headline.\n\n"
                f"{article['abstract']}"
            )
        return (
            "Write one concise New York Times-style headline based on this abstract and background. "
            "Use ONLY facts supported by the abstract or background. Return just the headline.\n\n"
            f"Abstract: {article['abstract']}{background}"
        )

    keywords = ", ".join(article.get("keywords") or []) or "None"
    if not background:
        return (
            "Write one concise New York Times-style headline based on this abstract and its keywords. "
            "Use ONLY facts supported by the abstract or keywords. Return just the headline.\n\n"
            f"Abstract: {article['abstract']}\nKeywords: {keywords}"
        )
    return (
        "Write one concise New York Times-style headline based on this abstract, its keywords, "
        "and background information. Use ONLY facts supported by the provided text. "
        "Return just the headline.\n\n"
        f"Abstract: {article['abstract']}\nKeywords: {keywords}{background}"
    )


def format_reranker_source(
    article: dict[str, Any],
    use_keywords: bool = True,
    use_wiki: bool = False,
) -> str:
    """Format the source passage passed alongside each candidate headline to the reranker."""
    parts = [f"Abstract: {article['abstract']}"]
    if use_keywords:
        keywords = ", ".join(article.get("keywords") or []) or "None"
        parts.append(f"Keywords: {keywords}")
    if use_wiki and article.get("wiki_context"):
        parts.append(str(article["wiki_context"]))
    return "\n".join(parts)


def sample_disjoint_train(
    train_articles: Sequence[dict[str, Any]],
    count: int,
    exclude_count: int = DEFAULT_EXCLUDE_TRAIN_SIZE,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Sample training articles strictly disjoint from the LoRA fine-tuning subset.

    finetune.py and finetune_context.py select their training articles via
    ``random.Random(seed).sample(train_articles, exclude_count)``. Excluding those
    exact rows prevents the reranker from training on generator-memorized examples.
    """
    if exclude_count > 0:
        if exclude_count >= len(train_articles):
            raise ValueError(
                f"exclude_count ({exclude_count}) must be smaller than train split ({len(train_articles)})."
            )
        used = random.Random(seed).sample(list(train_articles), exclude_count)
        used_ids = {row["id"] for row in used}
        pool = [row for row in train_articles if row["id"] not in used_ids]
    else:
        pool = list(train_articles)

    if count > len(pool):
        raise ValueError(
            f"Requested {count} disjoint training articles, but only {len(pool)} remain "
            f"after excluding {exclude_count} generator training articles."
        )
    # Use a derived seed so the disjoint sample is deterministic and independent of the excluded sample.
    return random.Random(seed + 1).sample(pool, count)


def compute_target_score(scores: dict[str, float], target_metric: str = "rougeL") -> float:
    """Extract the scalar ranking target from a candidate's metric dict."""
    if target_metric not in VALID_TARGET_METRICS:
        raise ValueError(f"Unknown target_metric {target_metric!r}; expected one of {VALID_TARGET_METRICS}.")
    if target_metric == "rougeL":
        return float(scores["rougeL"])
    if target_metric == "rouge_avg":
        return float((scores["rouge1"] + scores["rouge2"] + scores["rougeL"]) / 3.0)
    if target_metric == "bertscore_f1":
        if "bertscore_f1" not in scores:
            raise ValueError("Target metric 'bertscore_f1' requires BERTScore to be computed.")
        return float(scores["bertscore_f1"])
    if "bertscore_f1" not in scores:
        raise ValueError("Target metric 'hybrid' requires BERTScore to be computed.")
    return float(0.5 * scores["rougeL"] + 0.5 * scores["bertscore_f1"])


def score_candidates_batch(
    rows: list[dict[str, Any]],
    target_metric: str = "rougeL",
    compute_bertscore: bool = True,
    bert_device: str = "cpu",
    bert_batch_size: int = 128,
) -> list[dict[str, Any]]:
    """Score every candidate headline in every row against its reference headline."""
    from rouge_score import rouge_scorer

    if target_metric in ("bertscore_f1", "hybrid") and not compute_bertscore:
        raise ValueError(f"target_metric={target_metric!r} requires compute_bertscore=True.")

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    flat_preds: list[str] = []
    flat_refs: list[str] = []
    spans: list[tuple[int, int]] = []
    for row in rows:
        start = len(flat_preds)
        ref = row["reference"]
        for cand in row["candidates"]:
            flat_preds.append(cand)
            flat_refs.append(ref)
        spans.append((start, len(flat_preds)))

    bert_f1_values: list[float] | None = None
    if compute_bertscore and flat_preds:
        from bert_score import score as bert_score_fn

        _, _, bert_f1 = bert_score_fn(
            flat_preds,
            flat_refs,
            model_type="sentence-transformers/all-MiniLM-L6-v2",
            num_layers=6,
            device=bert_device,
            batch_size=bert_batch_size,
        )
        bert_f1_values = [float(value) for value in bert_f1.tolist()]

    scored_rows: list[dict[str, Any]] = []
    for row, (start, end) in zip(rows, spans):
        ref = row["reference"]
        candidate_scores: list[dict[str, float]] = []
        for offset, cand in enumerate(row["candidates"]):
            rouge = scorer.score(ref, cand)
            entry: dict[str, float] = {
                "rouge1": float(rouge["rouge1"].fmeasure),
                "rouge2": float(rouge["rouge2"].fmeasure),
                "rougeL": float(rouge["rougeL"].fmeasure),
            }
            if bert_f1_values is not None:
                entry["bertscore_f1"] = bert_f1_values[start + offset]
            entry["target"] = compute_target_score(entry, target_metric)
            candidate_scores.append(entry)

        scored_rows.append(
            {
                **row,
                "target_metric": target_metric,
                "candidate_scores": candidate_scores,
            }
        )
    return scored_rows


def evaluate_predictions(
    pairs: Sequence[dict[str, str]],
    compute_bertscore: bool = True,
    bert_device: str = "cpu",
) -> dict[str, float]:
    """Evaluate a list of {'reference', 'prediction'} dicts, matching baseline.py."""
    from rouge_score import rouge_scorer

    metrics = ["rouge1", "rouge2", "rougeL"]
    scorer = rouge_scorer.RougeScorer(metrics, use_stemmer=True)
    references = [row["reference"] for row in pairs]
    predictions = [row["prediction"] for row in pairs]
    zipped = list(zip(references, predictions))
    scores = [scorer.score(ref, pred) for ref, pred in zipped]

    results: dict[str, float] = {
        metric: mean(score_row[metric].fmeasure for score_row in scores) for metric in metrics
    }
    if compute_bertscore and predictions:
        from bert_score import score as bert_score_fn

        _, _, bert_f1 = bert_score_fn(
            predictions,
            references,
            model_type="sentence-transformers/all-MiniLM-L6-v2",
            num_layers=6,
            device=bert_device,
        )
        results["bertscore_f1"] = float(bert_f1.mean().item())
    results["exact_match"] = float(mean(ref == pred for ref, pred in zipped))
    results["median_prediction_words"] = float(median(len(pred.split()) for pred in predictions))
    results["median_reference_words"] = float(median(len(ref.split()) for ref in references))
    return results


def evaluate_from_precomputed_scores(
    rows: Sequence[dict[str, Any]],
    selected_indices: Sequence[int],
) -> dict[str, float]:
    """Fast evaluation using already-computed per-candidate scores in scored rows."""
    rouge1_vals: list[float] = []
    rouge2_vals: list[float] = []
    rougeL_vals: list[float] = []
    bert_vals: list[float] = []
    exact_vals: list[float] = []
    pred_lens: list[int] = []
    ref_lens: list[int] = []

    for row, idx in zip(rows, selected_indices):
        pred = row["candidates"][idx]
        ref = row["reference"]
        scores = row["candidate_scores"][idx]
        rouge1_vals.append(float(scores["rouge1"]))
        rouge2_vals.append(float(scores["rouge2"]))
        rougeL_vals.append(float(scores["rougeL"]))
        if "bertscore_f1" in scores:
            bert_vals.append(float(scores["bertscore_f1"]))
        exact_vals.append(1.0 if pred == ref else 0.0)
        pred_lens.append(len(pred.split()))
        ref_lens.append(len(ref.split()))

    report: dict[str, float] = {
        "rouge1": float(mean(rouge1_vals)),
        "rouge2": float(mean(rouge2_vals)),
        "rougeL": float(mean(rougeL_vals)),
    }
    if bert_vals and len(bert_vals) == len(rows):
        report["bertscore_f1"] = float(mean(bert_vals))
    report["exact_match"] = float(mean(exact_vals))
    report["median_prediction_words"] = float(median(pred_lens))
    report["median_reference_words"] = float(median(ref_lens))
    return report


def oracle_indices(rows: Sequence[dict[str, Any]], target_metric: str = "rougeL") -> list[int]:
    """Return the index of the highest-scoring candidate for each row."""
    indices: list[int] = []
    for row in rows:
        scores = [compute_target_score(entry, target_metric) for entry in row["candidate_scores"]]
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        indices.append(best_idx)
    return indices


def summarize_candidate_pool(
    rows: Sequence[dict[str, Any]],
    target_metric: str = "rougeL",
    seed: int = SEED,
) -> dict[str, Any]:
    """Compare greedy (candidate 0), random candidate, and oracle best-of-K."""
    rng = random.Random(seed)
    greedy_idx = [0 for _ in rows]
    random_idx = [rng.randrange(len(row["candidates"])) for row in rows]
    oracle_idx = oracle_indices(rows, target_metric=target_metric)

    greedy_metrics = evaluate_from_precomputed_scores(rows, greedy_idx)
    random_metrics = evaluate_from_precomputed_scores(rows, random_idx)
    oracle_metrics = evaluate_from_precomputed_scores(rows, oracle_idx)

    headroom = {
        key: float(oracle_metrics[key] - greedy_metrics[key])
        for key in ("rouge1", "rouge2", "rougeL", "bertscore_f1")
        if key in oracle_metrics and key in greedy_metrics
    }
    oracle_beats_greedy = sum(
        1
        for row, o_idx in zip(rows, oracle_idx)
        if compute_target_score(row["candidate_scores"][o_idx], target_metric)
        > compute_target_score(row["candidate_scores"][0], target_metric)
    )

    return {
        "articles": len(rows),
        "target_metric": target_metric,
        "mean_unique_candidates": float(mean(len(row["candidates"]) for row in rows)),
        "min_unique_candidates": int(min(len(row["candidates"]) for row in rows)),
        "oracle_beats_greedy_rate": float(oracle_beats_greedy / max(len(rows), 1)),
        "greedy": greedy_metrics,
        "random_candidate": random_metrics,
        "oracle": oracle_metrics,
        "oracle_headroom": headroom,
    }


def listnet_loss(
    logits: torch.Tensor,
    target_scores: torch.Tensor,
    temperature: float = DEFAULT_TEMPERATURE,
) -> torch.Tensor:
    """ListNet soft cross-entropy ranking loss over one article's K candidates.

    Returns a zero tensor (preserving grad graph) if there is < 2 candidates or
    all candidates have identical target scores.
    """
    if logits.ndim != 1 or target_scores.ndim != 1:
        raise ValueError("listnet_loss expects 1D tensors of shape (K,).")
    if logits.numel() < 2 or torch.allclose(target_scores, target_scores[0].expand_as(target_scores)):
        return logits.sum() * 0.0
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")

    target_probs = F.softmax(target_scores / temperature, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    return -(target_probs * log_probs).sum()


def pairwise_margin_loss(
    logits: torch.Tensor,
    target_scores: torch.Tensor,
    margin: float = 0.1,
    min_diff: float = 0.02,
) -> torch.Tensor:
    """Margin pairwise ranking loss across all ordered candidate pairs for one article."""
    if logits.ndim != 1 or target_scores.ndim != 1:
        raise ValueError("pairwise_margin_loss expects 1D tensors of shape (K,).")
    if logits.numel() < 2:
        return logits.sum() * 0.0

    score_diff = target_scores.unsqueeze(1) - target_scores.unsqueeze(0)
    mask = score_diff > min_diff
    if not mask.any():
        return logits.sum() * 0.0

    logit_diff = logits.unsqueeze(1) - logits.unsqueeze(0)
    pair_losses = F.relu(margin - logit_diff[mask])
    return pair_losses.mean()


def load_tokenizer(name_or_path: Path | str) -> Any:
    """Load a Hugging Face tokenizer, falling back to slow SentencePiece on conversion errors."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name_or_path)
    except Exception:
        return AutoTokenizer.from_pretrained(name_or_path, use_fast=False)


class HeadlineReranker:
    """Inference wrapper around a trained cross-encoder reranker checkpoint."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        device: str | torch.device | None = None,
        max_length: int = DEFAULT_MAX_LENGTH,
        use_keywords: bool = True,
        use_wiki: bool = False,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.use_keywords = use_keywords
        self.use_wiki = use_wiki

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: Path | str,
        device: str | torch.device | None = None,
        max_length: int | None = None,
    ) -> "HeadlineReranker":
        from transformers import AutoModelForSequenceClassification

        ckpt_path = Path(checkpoint_dir)
        meta_path = ckpt_path / "reranker_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        tokenizer = load_tokenizer(ckpt_path)
        model = AutoModelForSequenceClassification.from_pretrained(ckpt_path)
        return cls(
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length or meta.get("max_length", DEFAULT_MAX_LENGTH),
            use_keywords=meta.get("use_keywords", True),
            use_wiki=meta.get("use_wiki", False),
        )

    @torch.inference_mode()
    def score_candidates(
        self,
        source_text: str,
        candidates: Sequence[str],
        batch_size: int = 32,
    ) -> list[float]:
        """Return one scalar relevance/quality score per candidate headline."""
        if not candidates:
            return []
        all_scores: list[float] = []
        for start in range(0, len(candidates), batch_size):
            batch_cands = list(candidates[start : start + batch_size])
            encoded = self.tokenizer(
                [source_text] * len(batch_cands),
                batch_cands,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**encoded).logits.squeeze(-1)
            if logits.ndim == 0:
                all_scores.append(float(logits.item()))
            else:
                all_scores.extend(float(v) for v in logits.detach().cpu().tolist())
        return all_scores

    def rerank(
        self,
        article: dict[str, Any],
        candidates: Sequence[str],
        source_formatter: Callable[[dict[str, Any]], str] | None = None,
    ) -> tuple[str, list[float], int]:
        """Select the highest-scoring candidate for an article."""
        if not candidates:
            raise ValueError("candidates must be non-empty.")
        source_text = (
            source_formatter(article)
            if source_formatter is not None
            else format_reranker_source(
                article, use_keywords=self.use_keywords, use_wiki=self.use_wiki
            )
        )
        scores = self.score_candidates(source_text, candidates)
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        return candidates[best_idx], scores, best_idx
