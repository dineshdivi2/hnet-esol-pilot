import unittest

from hnet_smiles.boundary_audit import audit, balanced, cuts_from_starts, lex, measure, motif_occurrences


class BoundaryAuditTests(unittest.TestCase):
    def test_atom_tokens_and_motif_edges(self):
        smiles = "ClC(=O)O"
        tokens = lex(smiles)
        motifs = motif_occurrences(smiles, tokens)
        counts, _, matched, chunks = measure(smiles, [2], tokens, {1}, motifs)
        self.assertEqual(chunks, ["Cl", "C(=O)O"])
        self.assertEqual(counts["atom_internal_cuts"], 0)
        self.assertEqual(matched["C(=O)O"]["exact"], 1)
        counts, _, matched, _ = measure(smiles, [1], tokens, {1}, motifs)
        self.assertEqual(counts["atom_internal_cuts"], 1)
        self.assertEqual(counts["small_split_atom"], 1)
        self.assertEqual(matched["C(=O)O"]["contained"], 1)
        self.assertEqual(matched["C(=O)O"]["exact"], 0)
        self.assertEqual(lex("[nH]%10"), [(0, 4, "atom"), (4, 7, "ring")])

    def test_controls_keep_stage_two_candidate_set_and_count(self):
        example = dict(smiles="ClCCO", starts_including_bos=[[0, 1, 2, 4], [0, 2]])
        report, export = audit({"one": [example]}, 10, 17)
        self.assertEqual(cuts_from_starts([0, 1, 2], 5), [1])
        self.assertEqual(balanced([1, 3, 4], 3), [1, 3, 4])
        self.assertEqual(export[1]["available_cuts"], [1, 3])
        self.assertTrue(set(export[1]["matched_fixed"]["cuts"]) <= {1, 3})
        self.assertEqual(report["one"][1]["random_atom_cuts_expected"], 0.5)
        self.assertTrue(all(m["counts"]["cuts"] == 1 for m in report["one"][1]["methods"].values()))


if __name__ == "__main__":
    unittest.main()
