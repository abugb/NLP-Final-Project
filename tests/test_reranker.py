"""Offline unit and end-to-end smoke tests for the headline reranker pipeline."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from generate_candidates import (
    generate_candidates_batch,
    generate_split_candidates,
    infer_exclude_train_size,
)
from reranker import (
    HeadlineReranker,
    SEED,
    build_generator_prompt,
    clean_headline,
    compute_target_score,
    deduplicate_candidates,
    format_reranker_source,
    listnet_loss,
    pairwise_margin_loss,
    sample_disjoint_train,
    summarize_candidate_pool,
)
from train_reranker import build_eval_report, score_split, train_reranker


def _make_tiny_tokenizer(tmpdir: Path) -> BertTokenizer:
    vocab = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "abstract", ":", "keywords", "background", ",", ".",
        "pakistan", "election", "kenya", "oil", "prices", "surge",
        "talks", "resume", "city", "mayor", "signs", "new", "bill",
        "good", "bad", "generic", "news", "headline", "update", "none",
    ]
    vocab_path = tmpdir / "vocab.txt"
    vocab_path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    return BertTokenizer(vocab_file=str(vocab_path), do_lower_case=True)


def _make_tiny_model(vocab_size: int) -> BertForSequenceClassification:
    config = BertConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=1,
    )
    return BertForSequenceClassification(config)


def _synthetic_scored_rows(n: int = 8) -> list[dict]:
    rows = []
    for i in range(n):
        rows.append(
            {
                "id": f"nyt://article/{i}",
                "abstract": "City mayor signs new bill on oil prices in Kenya.",
                "keywords": ["Kenya", "Oil Prices"],
                "reference": "Kenya Mayor Signs New Oil Bill",
                "candidates": [
                    "Generic News Update",              # greedy (mediocre)
                    "Kenya Mayor Signs New Oil Bill",   # good candidate
                    "Bad Headline",                     # poor candidate
                ],
                "candidate_scores": [
                    {"rouge1": 0.20, "rouge2": 0.00, "rougeL": 0.20, "bertscore_f1": 0.40, "target": 0.20},
                    {"rouge1": 1.00, "rouge2": 1.00, "rougeL": 1.00, "bertscore_f1": 0.95, "target": 1.00},
                    {"rouge1": 0.00, "rouge2": 0.00, "rougeL": 0.00, "bertscore_f1": 0.25, "target": 0.00},
                ],
            }
        )
    return rows


class TestRerankerUtilities(unittest.TestCase):
    def test_prompts_match_existing_scripts(self) -> None:
        article = {
            "abstract": "The mayor signed the bill Tuesday.",
            "keywords": ["Politics", "New York"],
            "wiki_context": "Background: New York: New York is a city.",
        }
        # Exact match with baseline.headline_prompt
        expected_base = (
            "Write one concise New York Times-style headline based on this abstract. "
            "Use ONLY facts in the abstract. Return just the headline.\n\n"
            f"{article['abstract']}"
        )
        self.assertEqual(build_generator_prompt(article, use_keywords=False, use_wiki=False), expected_base)

        # Exact match with finetune_context.context_prompt
        expected_kw = (
            "Write one concise New York Times-style headline based on this abstract and its keywords. "
            "Use ONLY facts supported by the abstract or keywords. Return just the headline.\n\n"
            f"Abstract: {article['abstract']}\nKeywords: Politics, New York"
        )
        self.assertEqual(build_generator_prompt(article, use_keywords=True, use_wiki=False), expected_kw)

        # With wiki_context enabled
        wiki_prompt = build_generator_prompt(article, use_keywords=True, use_wiki=True)
        self.assertIn("Background: New York:", wiki_prompt)

        # Empty wiki_context falls back cleanly to keywords-only prompt
        no_wiki_article = {**article, "wiki_context": ""}
        self.assertEqual(
            build_generator_prompt(no_wiki_article, use_keywords=True, use_wiki=True),
            expected_kw,
        )

    def test_reranker_source_formatting(self) -> None:
        article = {
            "abstract": "Short abstract.",
            "keywords": ["Alpha", "Beta"],
            "wiki_context": "Background: Alpha: First letter.",
        }
        src_kw = format_reranker_source(article, use_keywords=True, use_wiki=False)
        self.assertEqual(src_kw, "Abstract: Short abstract.\nKeywords: Alpha, Beta")

        src_wiki = format_reranker_source(article, use_keywords=True, use_wiki=True)
        self.assertEqual(
            src_wiki,
            "Abstract: Short abstract.\nKeywords: Alpha, Beta\nBackground: Alpha: First letter.",
        )

    def test_sample_disjoint_train_has_zero_overlap(self) -> None:
        train_articles = [{"id": f"id-{i}", "abstract": f"abs {i}", "headline": f"hl {i}"} for i in range(500)]
        generator_used = random.Random(SEED).sample(train_articles, 100)
        generator_ids = {row["id"] for row in generator_used}

        disjoint = sample_disjoint_train(train_articles, count=150, exclude_count=100, seed=SEED)
        disjoint_ids = {row["id"] for row in disjoint}

        self.assertEqual(len(disjoint), 150)
        self.assertTrue(generator_ids.isdisjoint(disjoint_ids))

        # Deterministic across calls
        disjoint_again = sample_disjoint_train(train_articles, count=150, exclude_count=100, seed=SEED)
        self.assertEqual([r["id"] for r in disjoint], [r["id"] for r in disjoint_again])

    def test_infer_exclude_train_size_from_repo_adapter(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        self.assertEqual(
            infer_exclude_train_size("data/lora_keywords/adapter", project_dir=repo_root),
            1024,
        )
        self.assertEqual(infer_exclude_train_size("none", project_dir=repo_root), 0)

    def test_clean_and_deduplicate_candidates_keeps_greedy_first(self) -> None:
        self.assertEqual(clean_headline('  "First Line"\nSecond line  '), "First Line")
        cands, lps = deduplicate_candidates(
            ["  Greedy Headline ", "greedy headline", "", "Alt Headline\nextra", "ALT HEADLINE"],
            [-0.4, -0.5, -0.9, -0.6, -0.7],
        )
        self.assertEqual(cands, ["Greedy Headline", "Alt Headline"])
        self.assertEqual(lps, [-0.4, -0.6])

    def test_compute_target_score_modes(self) -> None:
        scores = {"rouge1": 0.6, "rouge2": 0.3, "rougeL": 0.4, "bertscore_f1": 0.8}
        self.assertAlmostEqual(compute_target_score(scores, "rougeL"), 0.4)
        self.assertAlmostEqual(compute_target_score(scores, "rouge_avg"), (0.6 + 0.3 + 0.4) / 3.0)
        self.assertAlmostEqual(compute_target_score(scores, "bertscore_f1"), 0.8)
        self.assertAlmostEqual(compute_target_score(scores, "hybrid"), 0.6)

    def test_ranking_losses_handle_ties_and_optimize(self) -> None:
        # Degenerate tied targets -> 0 loss, finite grad
        logits = torch.tensor([0.5, -0.2, 0.1], requires_grad=True)
        tied = torch.tensor([0.3, 0.3, 0.3])
        l_list = listnet_loss(logits, tied)
        self.assertAlmostEqual(float(l_list.item()), 0.0)
        l_list.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

        logits2 = torch.tensor([0.5, -0.2, 0.1], requires_grad=True)
        l_pair = pairwise_margin_loss(logits2, tied)
        self.assertAlmostEqual(float(l_pair.item()), 0.0)
        l_pair.backward()
        self.assertTrue(torch.isfinite(logits2.grad).all())

        # Optimizing ListNet pushes best candidate logit above worst
        param = torch.zeros(3, requires_grad=True)
        targets = torch.tensor([0.1, 0.9, 0.2])
        opt = torch.optim.SGD([param], lr=0.5)
        for _ in range(30):
            opt.zero_grad()
            loss = listnet_loss(param, targets, temperature=0.05)
            loss.backward()
            opt.step()
        self.assertEqual(int(torch.argmax(param).item()), 1)

        # Optimizing pairwise margin loss pushes best candidate logit above worst
        param2 = torch.zeros(3, requires_grad=True)
        opt2 = torch.optim.SGD([param2], lr=0.5)
        for _ in range(30):
            opt2.zero_grad()
            loss2 = pairwise_margin_loss(param2, targets, margin=0.2, min_diff=0.05)
            loss2.backward()
            opt2.step()
        self.assertEqual(int(torch.argmax(param2).item()), 1)


class TestRerankerEndToEnd(unittest.TestCase):
    def test_oracle_summary_and_training_pipeline(self) -> None:
        train_rows = _synthetic_scored_rows(8)
        val_rows = _synthetic_scored_rows(4)

        oracle_summary = summarize_candidate_pool(val_rows, target_metric="rougeL", seed=SEED)
        self.assertAlmostEqual(oracle_summary["greedy"]["rougeL"], 0.20)
        self.assertAlmostEqual(oracle_summary["oracle"]["rougeL"], 1.00)
        self.assertAlmostEqual(oracle_summary["oracle_headroom"]["rougeL"], 0.80)
        self.assertAlmostEqual(oracle_summary["oracle_beats_greedy_rate"], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            tokenizer = _make_tiny_tokenizer(tmpdir)
            model = _make_tiny_model(tokenizer.vocab_size)
            ckpt_dir = tmpdir / "checkpoint"

            saved_dir, history = train_reranker(
                model=model,
                tokenizer=tokenizer,
                train_rows=train_rows,
                val_rows=val_rows,
                checkpoint_dir=ckpt_dir,
                target_metric="rougeL",
                loss_type="listnet",
                epochs=5,
                lr=5e-3,
                grad_accum=2,
                max_length=64,
                device=torch.device("cpu"),
                backbone_name="tiny-bert-test",
            )

            self.assertEqual(len(history), 5)
            self.assertTrue((saved_dir / "reranker_meta.json").is_file())

            # Reload via HeadlineReranker wrapper and verify end-to-end eval report
            loaded = HeadlineReranker.from_pretrained(saved_dir, device="cpu")
            best_cand, scores, best_idx = loaded.rerank(val_rows[0], val_rows[0]["candidates"])
            self.assertEqual(len(scores), 3)
            self.assertEqual(best_cand, val_rows[0]["candidates"][best_idx])

            val_scores = score_split(
                loaded.model,
                loaded.tokenizer,
                val_rows,
                device=torch.device("cpu"),
                max_length=64,
            )
            report, pred_rows = build_eval_report(val_rows, val_scores, target_metric="rougeL")
            self.assertEqual(report["articles"], len(val_rows))
            self.assertEqual(len(pred_rows), len(val_rows))
            # On this clean synthetic separation, the tiny reranker should learn to beat greedy
            self.assertGreater(report["reranked"]["rougeL"], report["greedy"]["rougeL"])
            self.assertGreater(report["headroom_captured"]["rougeL"], 0.5)

            meta = json.loads((saved_dir / "reranker_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["backbone"], "tiny-bert-test")

            # Also verify pairwise margin loss training path end-to-end
            pairwise_dir = tmpdir / "checkpoint_pairwise"
            model_pw = _make_tiny_model(tokenizer.vocab_size)
            saved_pw, history_pw = train_reranker(
                model=model_pw,
                tokenizer=tokenizer,
                train_rows=train_rows,
                val_rows=val_rows,
                checkpoint_dir=pairwise_dir,
                target_metric="hybrid",
                loss_type="pairwise",
                epochs=2,
                lr=5e-3,
                articles_per_batch=2,
                grad_accum=1,
                max_length=64,
                device=torch.device("cpu"),
                backbone_name="tiny-bert-pairwise",
            )
            self.assertEqual(len(history_pw), 2)
            meta_pw = json.loads((saved_pw / "reranker_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_pw["loss"], "pairwise")
            self.assertEqual(meta_pw["target_metric"], "hybrid")

    def test_batched_generation_and_resume(self) -> None:
        class DummyBatch(dict):
            def to(self, _device):
                return self

        class DummyTokenizer:
            pad_token_id = 0
            eos_token_id = 1
            padding_side = "right"

            def apply_chat_template(self, messages, **_kwargs):
                return messages[0]["content"]

            def __call__(self, texts, **_kwargs):
                # Assert left-padding was activated for batched decoder generation
                assert self.padding_side == "left"
                batch = torch.tensor([[10 + i, 20 + i] for i in range(len(texts))], dtype=torch.long)
                return DummyBatch({"input_ids": batch, "attention_mask": torch.ones_like(batch)})

            def batch_decode(self, token_ids, **_kwargs):
                return [f"Headline {row[0].item()}-{row[1].item()}" for row in token_ids]

        class DummyModel:
            device = torch.device("cpu")

            def generate(self, input_ids, do_sample=False, num_return_sequences=1, **_kwargs):
                batch_size = input_ids.shape[0]
                if not do_sample:
                    suffix = torch.tensor([[100 + i, 0] for i in range(batch_size)], dtype=torch.long)
                    return torch.cat([input_ids, suffix], dim=1)
                rows = []
                for i in range(batch_size):
                    for k in range(num_return_sequences):
                        suffix = torch.tensor([200 + i, k + 1], dtype=torch.long)
                        rows.append(torch.cat([input_ids[i], suffix], dim=0))
                return torch.stack(rows, dim=0)

        tok = DummyTokenizer()
        model = DummyModel()
        batch_out = generate_candidates_batch(["p0", "p1", "p2"], tok, model, num_candidates=4)
        self.assertEqual(len(batch_out), 3)
        self.assertEqual(tok.padding_side, "right")  # restored cleanly
        for i, (cands, lps) in enumerate(batch_out):
            self.assertEqual(cands[0], f"Headline {100 + i}-0")
            self.assertEqual(len(cands), 4)
            self.assertEqual(lps, [None, None, None, None])

        # Verify line-level resume works when switching from batch_size=1 to batch_size=2
        articles = [
            {"id": f"id-{i}", "abstract": f"Abstract {i}", "keywords": ["K"], "headline": f"Ref {i}"}
            for i in range(5)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "train_candidates.jsonl"
            part1 = generate_split_candidates(
                "train", articles[:2], out_path, tok, model,
                use_keywords=True, use_wiki=False, num_candidates=4,
                temperature=0.8, top_p=0.9, max_new_tokens=32, seed=SEED, batch_size=1,
            )
            self.assertEqual(len(part1), 2)
            full = generate_split_candidates(
                "train", articles, out_path, tok, model,
                use_keywords=True, use_wiki=False, num_candidates=4,
                temperature=0.8, top_p=0.9, max_new_tokens=32, seed=SEED, batch_size=2,
            )
            self.assertEqual([r["id"] for r in full], [a["id"] for a in articles])

    def test_multi_article_batch_matches_grad_accum_gradients(self) -> None:
        import copy

        with tempfile.TemporaryDirectory() as tmp:
            tokenizer = _make_tiny_tokenizer(Path(tmp))
            cfg = BertConfig(
                vocab_size=tokenizer.vocab_size,
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=64,
                num_labels=1,
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
            )
            torch.manual_seed(0)
            m1 = BertForSequenceClassification(cfg).train()
            m4 = copy.deepcopy(m1).train()

            articles = [
                ("Abstract: short kenya news.", ["Kenya", "Generic News", "Good"]),
                ("Abstract: city mayor signs new bill on oil prices surge.", ["Oil Prices", "Bad"]),
                ("Abstract: pakistan election talks resume today.", ["Election", "Talks", "New", "Bill"]),
                ("Abstract: headline update.", ["Update", "Headline"]),
            ]
            targets = [
                torch.tensor([0.2, 0.8, 0.4]),
                torch.tensor([0.9, 0.1]),
                torch.tensor([0.3, 0.2, 0.9, 0.5]),
                torch.tensor([0.4, 0.7]),
            ]

            m1.zero_grad()
            logits1 = []
            for (src, cands), tgt in zip(articles, targets):
                enc = tokenizer([src] * len(cands), cands, padding=True, truncation=True, max_length=64, return_tensors="pt")
                lg = m1(**enc).logits.squeeze(-1).float()
                logits1.append(lg.detach())
                (listnet_loss(lg, tgt) / 4).backward()

            m4.zero_grad()
            flat_s, flat_c, counts = [], [], []
            for src, cands in articles:
                flat_s.extend([src] * len(cands))
                flat_c.extend(cands)
                counts.append(len(cands))
            enc4 = tokenizer(flat_s, flat_c, padding=True, truncation=True, max_length=64, return_tensors="pt")
            split_lg = torch.split(m4(**enc4).logits.squeeze(-1).float(), counts)
            torch.stack([listnet_loss(lg, tgt) for lg, tgt in zip(split_lg, targets)]).mean().backward()

            max_logit_diff = max((a - b.detach()).abs().max().item() for a, b in zip(logits1, split_lg))
            max_grad_diff = max((p1.grad - p4.grad).abs().max().item() for p1, p4 in zip(m1.parameters(), m4.parameters()))
            self.assertLess(max_logit_diff, 1e-5)
            self.assertLess(max_grad_diff, 1e-5)


if __name__ == "__main__":
    unittest.main()
