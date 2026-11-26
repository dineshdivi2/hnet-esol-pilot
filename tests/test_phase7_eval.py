import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from hnet_smiles.phase7_data import digest, label_order, save_json
from hnet_smiles.phase7_eval import run, score


def fixture(root):
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    names = [f"C{i:02d}" for i in range(36)]
    rows = [dict(smiles=text, labels={"property": i % 2, "heavy_atoms": i},
                 pretraining_scaffold_seen=i % 3 == 0) for i, text in enumerate(names)]
    splits = dict(train=rows[:20], validation=rows[20:28], test=rows[28:])
    variants = {row["smiles"]: [row["smiles"], row["smiles"] + "X"] for row in rows[28:]}
    texts = sorted(set(names) | {v[1] for v in variants.values()})
    seed = 17
    order = label_order(splits["train"], "property", True, seed)
    protocol = dict(schema=1, config=dict(checkpoint_run="chembl36-million-01", fractions=[.1, .5, 1],
                    seeds=[seed], minimum_class_count=2, regularization=[1.], heads=["linear", "mlp"]),
                    corpus_sha256="fixture", texts=texts,
                    datasets=dict(bbbp=dict(kind="classification", tasks=["property"], splits=splits,
                        post_filter_audit={}, label_orders={"property": {str(seed): order}})),
                    structure=splits, robustness={"bbbp": variants},
                    hard_queries=[dict(canonical=names[28], alternate=names[28] + "X", negatives=[names[29]],
                                       negative_histogram_cosines=[.99], positive_histogram_cosine=1.)])
    save_json(root / "protocol.json", protocol)
    sha = digest((root / "protocol.json").read_bytes())
    save_json(cache / "status.json", dict(status="complete", models_completed=3, protocol_sha256=sha))
    native = np.array([[int(text[1:3]) % 2, int(text[1:3]), 1.] for text in texts], dtype=np.float32)
    projected = np.pad(native, ((0, 0), (0, 125)))
    for model in ("learned", "fixed", "byte"):
        meta = dict(protocol_sha256=sha, checkpoint=dict(epoch=5, identity=dict(model=model, manifest_sha256="fixture")),
                    packed_positions=100, captured_positions={})
        np.savez(cache / f"{model}.npz", metadata=json.dumps(meta),
                 native__multiscale_mean=native, p128__multiscale_mean=projected)
    return order


class Phase7EvaluationTest(unittest.TestCase):
    def test_cached_heads_and_figures(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            order = fixture(root)
            self.assertEqual(len(set(order)), 20)
            report = run(root / "protocol.json", root / "cache", root / "report")
            readout = report["models"]["learned"]["readouts"]["p128__multiscale_mean"]
            first = readout["probes"][0]
            self.assertEqual(first["status"], "insufficient_labels_or_classes")
            full = next(row for row in readout["probes"] if row["dataset"] == "bbbp" and row["fraction"] == 1
                        and row["head"] == "linear")
            self.assertEqual(full["test"], 1.)
            self.assertEqual(full["robustness"]["mean_absolute_change"], 0.)
            self.assertEqual(readout["geometry"]["structural"]["near_tie"]["top1"], 1.)
            self.assertTrue(report["matched_seed_differences"])
            self.assertEqual(len(list((root / "report").glob("*.png"))), 4)
            self.assertIsNone(score([0, 1], [0, 1], True, 2))
            (root / "protocol.json").write_bytes((root / "protocol.json").read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "different protocol|another protocol"):
                run(root / "protocol.json", root / "cache", root / "report")
