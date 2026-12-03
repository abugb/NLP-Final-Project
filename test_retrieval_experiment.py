import json
import tempfile
import unittest
from pathlib import Path
from retrieval_experiment import prompt, select_rows, ensure_manifest


class ExperimentIntegrityTests(unittest.TestCase):
    def test_reference_never_in_prompt(self):
        row = {"abstract": "A person spoke.", "keywords": ["Person"],
               "reference": "SECRET_REFERENCE_MARKER", "wiki_context": "Background: Person"}
        for system in ("keywords_original", "keywords_control", "keywords_wiki"):
            self.assertNotIn("SECRET_REFERENCE_MARKER", prompt(row, system))

    def test_empty_retrieval_is_identical_to_control(self):
        row = {"abstract": "Text", "keywords": [], "wiki_context": ""}
        self.assertEqual(prompt(row, "keywords_control"), prompt(row, "keywords_wiki"))

    def test_context_is_the_only_treatment_difference(self):
        row = {"abstract": "Text", "keywords": ["K"], "wiki_context": "Background: Known entity."}
        self.assertEqual(prompt(row, "keywords_control").replace("Background: None", row["wiki_context"]),
                         prompt(row, "keywords_wiki"))

    def test_resume_rejects_changed_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            ensure_manifest(out, {"seed": 50})
            ensure_manifest(out, {"seed": 50})
            with self.assertRaises(ValueError):
                ensure_manifest(out, {"seed": 51})

    def test_duplicate_ids_fail_before_generation(self):
        row = {"id": "id", "abstract": "Text", "keywords": [], "reference": "Title"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            path.write_text("\n".join(json.dumps(row) for _ in range(2)))
            with self.assertRaises(ValueError):
                select_rows(path, 0)


if __name__ == "__main__":
    unittest.main()
