import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from protein_benchmark.protocol import (
    Record, audit_manifest, compression_by_length, fixed_starts, masked_example,
)


class ProteinProtocolTests(unittest.TestCase):
    def setUp(self):
        self.train = Record("a", "family-a", "train", "ACDEFGHIKLMNPQRSTVWY")
        self.validation = Record("b", "family-b", "validation", "CMNPQRSTV")
        self.test = Record("c", "family-c", "test", "YYFFHH")
        self.records = [self.train, self.validation, self.test]

    def test_manifest_reports_unverified_alignments_and_family_coverage(self):
        report = audit_manifest(self.records)
        self.assertEqual(report["families_by_split"], {"train": 1, "validation": 1, "test": 1})
        self.assertEqual(report["family_counts_by_split_and_length"]["validation"], {"1–255": 1})
        self.assertEqual(report["missing_splits"], [])
        self.assertIsNone(report["cross_split_alignment_hits"])

    def test_manifest_catches_families_exact_duplicates_and_short_fragments(self):
        leaked = Record("d", "family-a", "test", self.train.sequence)
        row = {"left": "a", "right": "b", "identity": "0.35",
               "left_coverage": "0.4", "right_coverage": "0.9"}
        report = audit_manifest(self.records + [leaked], [row])
        self.assertEqual(report["cross_split_families"], ["family-a"])
        self.assertEqual(report["cross_split_exact_sequences"], 1)
        self.assertEqual(report["cross_split_alignment_hits"], [("a", "b")])

    def test_masked_truth_cannot_change_the_input_or_the_mask(self):
        inputs, positions, labels = masked_example(self.train, 19)
        changed = list(self.train.sequence)
        for position in positions:
            changed[position] = "Y" if changed[position] != "Y" else "A"
        altered = Record("a", "family-a", "train", "".join(changed))
        changed_inputs, changed_positions, changed_labels = masked_example(altered, 19)
        self.assertEqual((inputs, positions), (changed_inputs, changed_positions))
        self.assertEqual(inputs.count("?"), len(labels))
        self.assertNotEqual(labels, changed_labels)

    def test_fixed_spans_partition_the_sequence_at_the_requested_budget(self):
        for length in (1, 13, 257, 1024):
            for chunks in {1, length, max(1, round(length / 5))}:
                starts = fixed_starts(length, chunks)
                spans = [end - start for start, end in zip(starts, (*starts[1:], length))]
                self.assertEqual((starts[0], len(spans), sum(spans)), (0, chunks, length))
                self.assertGreaterEqual(min(spans), 1)
                self.assertLessEqual(max(spans) - min(spans), 1)

    def test_equal_global_budget_can_hide_opposite_gaps_by_length(self):
        report = compression_by_length([(250, 40, 50), (500, 110, 100)])
        self.assertEqual(sum(row["learned"] - row["fixed"] for row in report.values()), 0)
        self.assertEqual(report["1–255"]["relative_chunk_gap"], -0.2)
        self.assertEqual(report["256–511"]["relative_chunk_gap"], 0.1)

    def test_cli_outputs_json_and_fails_on_split_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.tsv"
            leaked = Record("d", "family-a", "test", "WCDEF")
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=vars(self.train).keys(), delimiter="\t")
                writer.writeheader()
                writer.writerows(vars(record) for record in [*self.records, leaked])
            result = subprocess.run([sys.executable, "-m", "protein_benchmark.protocol", str(path)],
                                    capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(json.loads(result.stdout)["cross_split_families"], ["family-a"])
