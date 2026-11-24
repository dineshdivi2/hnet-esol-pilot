from collections import Counter
import unittest

from hnet_smiles.deep_comparison import imported_history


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
