import unittest

from hnet_smiles.batch_calibration import choose_configuration, learning_rate_factor, retrieval_pairs


class BatchCalibrationTest(unittest.TestCase):
    def test_warmup_depends_on_bytes_and_caps_at_the_base_rate(self):
        self.assertEqual(learning_rate_factor(125, 1000), 0.125)
        self.assertEqual(learning_rate_factor(500, 1000), 0.5)
        self.assertEqual(learning_rate_factor(1000, 1000), 1)
        self.assertEqual(learning_rate_factor(2000, 1000), 1)

    def test_selection_uses_validation_bpb_for_stable_arms(self):
        arms = {
            "a": {"status": "complete", "best_validation_bpb": 1.1, "test_score": 1.0},
            "b": {"status": "unstable", "best_validation_bpb": 0.5},
            "c": {"status": "complete", "best_validation_bpb": 0.9, "test_score": 0.1},
            "d": {"status": "complete", "best_validation_bpb": 1.0},
        }
        self.assertEqual(choose_configuration(arms), "c")
        arms["b"]["status"] = "deadline_reached"
        self.assertIsNone(choose_configuration(arms))

    def test_validation_pairs_use_fixed_alternative_serializations(self):
        validation = ["CCO", "CC(=O)O", "Oc1ccccc1", "CCOC"]
        first = retrieval_pairs(validation)
        self.assertEqual(first, retrieval_pairs(validation))
        self.assertGreaterEqual(len(first), 2)
        for row in first:
            self.assertIn(row["canonical"], validation)
            self.assertNotEqual(row["canonical"], row["alternate"])
