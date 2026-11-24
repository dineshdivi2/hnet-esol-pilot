import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hnet_smiles.downstream import (
    CHECKPOINTS, assign_splits, binary_metrics, evaluate, parse_properties, serialization_metrics,
)


class ToyBackbone(torch.nn.Module):
    config = SimpleNamespace(d_model=[4])

    def __init__(self):
        super().__init__()
        self.embeddings = torch.nn.Embedding(258, 4)

    def backbone(self, encoded, cu_seqlens, max_seqlen):
        return encoded, ()


class DownstreamTests(unittest.TestCase):
    def test_canonical_overlap_and_conflicting_labels(self):
        raw = b"smiles,p_np\nOCC,1\nCCO,1\nCCCC,0\nC1CCCCC1,1\nC1CCCCC1,0\n"
        records, stats = parse_properties(raw, "BBBP.csv", ("p_np",), {"CCO"})
        self.assertEqual([row["smiles"] for row in records], ["CCCC"])
        self.assertEqual(stats["exact_pretraining_overlap"], 1)
        self.assertEqual(stats["conflicting_task_labels"], 1)

    def test_splits_do_not_separate_scaffold_groups(self):
        records = [{"group": f"group-{group}", "labels": {"endpoint": label}}
                   for group in range(24) for label in (0, 1)]
        splits = assign_splits(records, ("endpoint",))
        groups = [{row["group"] for row in rows} for rows in splits.values()]
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))
        self.assertEqual(sum(map(len, splits.values())), len(records))

    def test_ranking_metrics_handle_ties_and_missing_class(self):
        tied = binary_metrics([0, 1], [0.5, 0.5])
        self.assertEqual(tied["auroc"], 0.5)
        self.assertEqual(tied["average_precision_positive"], 0.5)
        self.assertEqual(binary_metrics([0, 1], [0.1, 0.9])["average_precision_negative"], 1.0)
        self.assertIsNone(binary_metrics([0, 0], [0.1, 0.3])["auroc"])

    def test_retrieval_does_not_count_ties_as_top_one(self):
        identity = torch.eye(2)
        self.assertEqual(serialization_metrics(identity, identity)["retrieval_top1"], 1.0)
        duplicated = torch.ones(2, 2)
        self.assertEqual(serialization_metrics(duplicated, duplicated)["retrieval_top1"], 0.0)

    def test_small_cpu_evaluator_saves_and_resumes(self):
        records = [{"smiles": smiles, "labels": {"property": label}, "pretraining_scaffold_seen": False}
                   for label, smiles in enumerate(("CCO", "CCN"))]
        data = {"chembl_manifest_sha256": "training_set",
                "representation_pairs": [{"canonical": "CCO", "alternate": "OCC"},
                                         {"canonical": "CCN", "alternate": "NCC"}],
                "datasets": {"toy": {"tasks": ["property"], "counts": {},
                                     "splits": {split: records for split in ("train", "validation", "test")}}}}

        def load_dummy(*_):
            model = ToyBackbone()
            weights = {k: v.clone() for k, v in model.state_dict().items()}
            return model, weights, {"epoch": 6}

        with tempfile.TemporaryDirectory() as temp, patch("hnet_smiles.downstream.DEVICE", torch.device("cpu")), \
                patch("hnet_smiles.downstream.PROBE_STEPS", 1), patch("hnet_smiles.downstream.TUNE_STEPS", 1), \
                patch("hnet_smiles.downstream.print_stage"), patch("hnet_smiles.downstream.load_model",
                                                                  side_effect=load_dummy) as load:
            manifest = Path(temp) / "manifest.json"
            output = Path(temp) / "output.json"
            manifest.write_text(json.dumps(data), encoding="utf-8")
            previous_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                early_names = tuple(name for name in CHECKPOINTS if name.endswith("-a"))
                best_names = tuple(name for name in CHECKPOINTS if name.endswith("-best"))
                early = evaluate(manifest, Path(temp), output, checkpoint_selection=early_names)
                self.assertEqual(tuple(early["checkpoints"]), early_names)
                report = evaluate(manifest, Path(temp), output, checkpoint_selection=best_names)
                self.assertEqual(tuple(report["checkpoints"]), early_names + best_names)
                self.assertEqual(report, evaluate(manifest, Path(temp), output))
                self.assertEqual(load.call_count, len(CHECKPOINTS))
            finally:
                torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
