from collections import Counter
import unittest

from hnet_smiles.deep_comparison import imported_history, needs_extension


class ResumeHistoryTest(unittest.TestCase):
    def test_carries_existing_bytes_updates_and_timing(self):
        identity = dict(base_lr=.0003, batch_size=512, manifest_sha256="hash", seed=17,
                        parameters=45691456, group_rates=[.0009], warmup_bytes=500, configuration="a")
        history = [dict(pass_number=n, bytes=n * 1000, updates=196 * n, training_seconds=n * 25,
                        span_histogram={"4": 3}) for n in range(1, 6)]
        saved = [row | {"span_histogram": Counter({4: 3})} for row in history]
        metrics = {"identity": identity, "status": "complete", "history": history}
        state = {"identity": identity, "epoch": 5, "report": {"history": saved}}
        self.assertEqual(imported_history(state, metrics, identity, 1000)[-1]["training_seconds"], 125)
        with self.assertRaisesRegex(ValueError, "does not match"):
            imported_history(state, metrics, identity | {"batch_size": 1024}, 1000)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            imported_history(state, metrics, identity, 999)

    def test_extension_requires_a_meaningful_decline_through_pass_twenty(self):
        history = [{"validation_bpb": value} for value in [1.0] * 17 + [.912, .909, .906]]
        report = dict(history=history, status="complete", best_pass=20)
        self.assertTrue(needs_extension(report))
        self.assertFalse(needs_extension(report | {"best_pass": 19}))
        history[-2]["validation_bpb"] = .913
        self.assertFalse(needs_extension(report))
