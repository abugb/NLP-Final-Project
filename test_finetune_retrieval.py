import unittest
from finetune_retrieval import shard_indices, training_prompt, settings


class MatchedTrainingTests(unittest.TestCase):
    def test_reference_cannot_leak_to_prompt(self):
        row = {"abstract": "A director won a prize.", "keywords": ["Film"],
               "wiki_context": "Background: A director makes films.", "reference": "SECRET_TARGET"}
        for system in ("control", "wiki"):
            self.assertNotIn("SECRET_TARGET", training_prompt(row, system))
        row["wiki_context"] = ""
        self.assertEqual(training_prompt(row, "control"), training_prompt(row, "wiki"))

    def test_control_and_treatment_differ_only_in_background(self):
        row = {"abstract": "A director won a prize.", "keywords": [],
               "wiki_context": "Background: Example background."}
        self.assertEqual(training_prompt(row, "control").replace("Background: None", row["wiki_context"]),
                         training_prompt(row, "wiki"))

    def test_shards_cover_every_example_once(self):
        for size in (1, 100, 5301):
            for shards in (1, 2, 3, 4):
                combined = [i for s in range(shards) for i in shard_indices(size, s, shards)]
                self.assertEqual(combined, list(range(size)))

    def test_same_upstream_budget(self):
        config = settings()
        self.assertEqual(config["training_examples"], config["optimizer_steps"] * config["accumulation_steps"])
        self.assertEqual(config["target_modules"], ["q_proj", "v_proj"])


if __name__ == "__main__":
    unittest.main()
