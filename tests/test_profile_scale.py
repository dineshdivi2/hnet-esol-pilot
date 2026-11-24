import unittest
from itertools import chain
from unittest.mock import patch

import torch

from hnet_smiles.profile_scale import cuda_activity, label_modules, make_workload, summarize_trace


class RoutingModule(torch.nn.Identity):
    pass


class ProfileScaleTests(unittest.TestCase):
    def test_layout_keeps_molecules_and_length_extremes_disjoint(self):
        molecules = ["C" * n for n in range(3, 67)]
        with patch("hnet_smiles.profile_scale.SAMPLE", 32):
            sampled = list(chain.from_iterable(make_workload(molecules, "shuffled", 8)))
            bucketed = list(chain.from_iterable(make_workload(molecules, "length_bucketed", 8)))
            short = list(chain.from_iterable(make_workload(molecules, "short_only", 8)))
            long = list(chain.from_iterable(make_workload(molecules, "long_only", 8)))
        self.assertEqual(set(sampled), set(bucketed))
        self.assertEqual(bucketed[:8], short)
        self.assertEqual(bucketed[-8:], long)
        self.assertTrue(set(short).isdisjoint(long))
        self.assertLess(max(map(len, short)), min(map(len, long)))

    def test_gpu_activity_clips_and_merges_overlapping_intervals(self):
        trace = {"traceEvents": [
            dict(ph="X", name="step::whole_training_step", ts=10, dur=50),
            dict(ph="X", cat="kernel", ts=8, dur=15),
            dict(ph="X", cat="gpu_memcpy", ts=20, dur=12),
            dict(ph="X", cat="gpu_memset", ts=55, dur=20),
            dict(ph="X", cat="runtime", ts=32, dur=23),
        ]}
        result = cuda_activity(trace)
        self.assertEqual(result["gpu_activity_union_us"], 27)
        self.assertAlmostEqual(result["gpu_activity_fraction"], 0.54)

    def test_component_markers_are_scoped_to_the_profiler(self):
        model = torch.nn.Sequential(RoutingModule())
        value = torch.ones(1)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            with label_modules(model):
                torch.testing.assert_close(model(value), value)
            model(value)
        observed, = summarize_trace(prof)["component_and_phase_spans"]
        self.assertEqual(observed["name"], "component::routing::0")
        self.assertEqual(observed["calls"], 1)


if __name__ == "__main__":
    unittest.main()
