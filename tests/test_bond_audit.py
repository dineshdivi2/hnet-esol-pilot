import unittest

from hnet_smiles.bond_audit import audit, measure, profile, rows_from_examples


class BondAuditTests(unittest.TestCase):
    def test_branch_return_and_text_neighbors_use_graph_edges(self):
        molecule = profile("CC(=O)O")
        self.assertEqual(molecule.disconnected_neighbors, ((2, 3),))
        self.assertEqual({bond.atoms: bond.syntax for bond in molecule.bonds}[(1, 3)], "branch_return")
        counts = measure(molecule, [3, 6])
        self.assertEqual(counts["graph_bond/all/total"], 3)
        self.assertEqual(counts["consecutive_nonbonded/total"], 1)
        self.assertEqual(counts["graph_bond/double/different_chunks"], 1)
        self.assertEqual(counts["notation/double/explicit/total"], 1)
        self.assertEqual(counts["substructure/carboxyl/same_chunk"], 0)
        counts = measure(molecule, [1])
        self.assertEqual(counts["substructure/carboxyl/same_chunk"], 1)

    def test_aromatic_ring_notation_and_split_atom(self):
        molecule = profile("Clc%10ccccc%10.C#N")
        counts = measure(molecule, [1, 4])
        self.assertEqual(counts["split_atoms"], 1)
        self.assertEqual(counts["graph_bond/single/split_atom"], 1)
        self.assertEqual(counts["graph_bond/aromatic/total"], 6)
        self.assertEqual(counts["traversal/ring_closure/total"], 1)
        self.assertEqual(counts["notation/aromatic/implicit/total"], 6)
        self.assertEqual(counts["notation/triple/explicit/total"], 1)
        self.assertEqual(counts["token/ring/cut_inside"], 1)

    def test_controls_match_stage_counts(self):
        rows = rows_from_examples("variant", [
            dict(smiles="CC(=O)O", starts_including_bos=[[0, 2, 4, 7], [0, 2, 7]])
        ])
        result = audit(rows, draws=4)
        for stage_number, data in result["variants"]["variant"].items():
            self.assertTrue(all(m["cuts"] == 4 - int(stage_number) for m in data["methods"].values()))


if __name__ == "__main__":
    unittest.main()
