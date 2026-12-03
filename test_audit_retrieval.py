import unittest
from audit_retrieval import clustered_bootstrap


class ClusterBootstrapTests(unittest.TestCase):
    def test_identical_predictions_have_zero_effect(self):
        result = clustered_bootstrap([[0., 0., 0.]] * 3, ["same", "same", "other"], draws=1000)
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["largest_group"], 2)
        self.assertEqual(result["mean_delta"], [0., 0., 0.])
        self.assertEqual(result["ci95"], [[0., 0.]] * 3)

    def test_group_resampling_preserves_article_weights(self):
        result = clustered_bootstrap([[1.], [1.], [0.]], ["same", "same", "other"], draws=1000)
        self.assertAlmostEqual(result["mean_delta"][0], 2 / 3)
        self.assertEqual(result["ci95"][0], [0., 1.])


if __name__ == "__main__":
    unittest.main()
