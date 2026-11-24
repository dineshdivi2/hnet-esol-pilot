import gzip
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hnet_smiles.chembl import partition, profile_batch, write_manifest
from hnet_smiles.scale import calibrate_strides


class ChemblTests(unittest.TestCase):
    def test_deduplication_and_nested_manifest(self):
        counts = Counter()
        data = partition([profile_batch(["CCO", "OCC", "c1ccccc1C", "c1ccccc1O", "C.C"])], counts)
        self.assertEqual(counts["duplicates"], 1)
        self.assertEqual(counts["filtered_input"], 1)
        self.assertIn(2, [sum(group == "scaffold:c1ccccc1" for _, _, group in rows)
                          for rows in data.values()])
        for rows in data.values():
            rows.sort()
        with TemporaryDirectory() as folder:
            full = Path(folder) / "full.json.gz"
            small = Path(folder) / "small.json"
            write_manifest(full, data, dict.fromkeys(data, 10), {})
            write_manifest(small, data, dict.fromkeys(data, 1), {})
            full_splits = json.loads(gzip.decompress(full.read_bytes()))["splits"]
            small_splits = json.loads(small.read_text(encoding="utf-8"))["splits"]
            self.assertEqual(sum(map(len, full_splits.values())), 3)
            self.assertEqual(small_splits, {key: rows[:1] for key, rows in full_splits.items()})

    def test_calibration_matches_observed_aggregate_when_feasible(self):
        lengths = [17, 31, 52]
        targets = [44, 16]
        strides = calibrate_strides(lengths, [{"output_positions": target} for target in targets])
        for stride, target in zip(strides, targets, strict=True):
            lengths = [1 + (length - 1) * 1000 // stride for length in lengths]
            self.assertLessEqual(abs(sum(lengths) - target), 1)
