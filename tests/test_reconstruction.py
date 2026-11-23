import tempfile
import unittest
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path

import torch
from rdkit import Chem

from mol_reconstruction.data import (
    ATOM_CLASSES, BOND_TYPES, Visible, batch_graphs, corrupt, graph_from_smiles, prepare_manifest,
)
from mol_reconstruction.evaluation import assemble, group_checks
from mol_reconstruction.model import METHODS, MoleculeAutoencoder, reconstruction_loss
from mol_reconstruction.train import run_method


class ReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_manifest_is_deterministic_and_deduplicates_across_sources(self):
        first = b"smiles,unused\nCCO,a\nCCN,b\nCC(=O)O,c\nC1CC1,d\nC1CCC1,e\nc1ccccc1,f\nCCF,g\nCCCC,h\n"
        second = b"smiles\nOCC\nC/C=C/C\nC/C=C\\C\nCCCl\nCCBr\nCC(C)C\n"
        manifest = prepare_manifest((("a", first), ("b", second)))
        other = prepare_manifest((("b", second), ("a", first)))
        self.assertEqual(manifest, other)
        all_rows = [row for rows in manifest["splits"].values() for row in rows]
        self.assertEqual(len(all_rows), 13)
        self.assertEqual(next(row["sources"] for row in all_rows if row["smiles"] == "CCO"), ["a", "b"])
        self.assertEqual(len({row["split_group"] for row in all_rows if "=" in row["smiles"] and "/" in row["smiles"]}), 1)
        groups = [{row["split_group"] for row in rows} for rows in manifest["splits"].values()]
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))

    def test_graph_metadata_and_oracle_assembly(self):
        for smiles in ("Clc1ccccc1", "C[C@H](O)F", "C/C=C/C", "[Na+].[Cl-]", "CC(=O)O"):
            with self.subTest(smiles=smiles):
                graph = graph_from_smiles(smiles, include_groups=True)
                self.assertEqual(len(graph.bonds), len(graph.atoms) * (len(graph.atoms) - 1) // 2)
                self.assertEqual(int((graph.bonds > 0).sum()), len(graph.bond_annotations))
                self.assertEqual(len(graph.atom_annotations), len(graph.atoms))
                if "@" in smiles:
                    self.assertTrue(any(chiral for _, chiral in graph.atom_annotations))
                if "/" in smiles:
                    self.assertTrue(any(stereo for _, _, stereo, _, _ in graph.bond_annotations))
                view, target = corrupt(graph, 7, atom_rate=0.6, bond_rate=0.6)
                assembled = assemble(view, target.atoms, target.bonds)
                self.assertIsNotNone(assembled)
                self.assertEqual(Chem.MolToSmiles(assembled, isomericSmiles=False),
                                 Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False))

    def test_hidden_targets_cannot_change_inputs_or_predictions(self):
        graph = graph_from_smiles("CC(=O)Oc1ccccc1", include_groups=True)
        view, target = corrupt(graph, 19, atom_rate=0.5, bond_rate=0.5)
        new_atoms = graph.atoms.clone()
        new_atoms[target.order[view.atom_mask], 0] = 0
        old_pairs = {tuple(sorted(pair)) for pair in target.order[view.queries].T.tolist()}
        new_bonds = graph.bonds.clone()
        for i, pair in enumerate(graph.pairs.T.tolist()):
            if tuple(pair) in old_pairs:
                new_bonds[i] = (new_bonds[i] + 1) % len(BOND_TYPES)
        changed = replace(graph, smiles="unused target", atoms=new_atoms, bonds=new_bonds, groups={})
        other, other_target = corrupt(changed, 19, atom_rate=0.5, bond_rate=0.5)
        self.assertFalse(torch.equal(target.bonds, other_target.bonds))
        for field in fields(Visible):
            name = field.name
            if name != "sizes":
                self.assertTrue(torch.equal(getattr(view, name), getattr(other, name)), name)
        model = MoleculeAutoencoder("adaptive", width=16).eval()
        with torch.no_grad():
            torch.testing.assert_close(model(view)[1], model(other)[1], rtol=0, atol=0)

    def test_gradient_and_matched_connected_groups_in_variable_batches(self):
        pairs = [corrupt(graph_from_smiles(smiles, include_groups=True), i)
                 for i, smiles in enumerate(("CO.CCCC", "CC(=O)Oc1ccccc1", "Cl"))]
        view, targets = batch_graphs(pairs)
        counts = {}
        for method in METHODS:
            model = MoleculeAutoencoder(method, width=16, keep=0.55)
            atom_logits, bond_logits, encoding = model(view)
            self.assertEqual([x.shape for x in atom_logits], [(int(view.atom_mask.sum()), n) for n in ATOM_CLASSES])
            self.assertEqual(bond_logits.shape, (view.queries.shape[1], len(BOND_TYPES)))
            self.assertEqual(len(encoding.assignment), sum(view.sizes))
            self.assertEqual(sum(encoding.counts), len(encoding.features))
            self.assertTrue((encoding.edges[0] != encoding.edges[1]).all())
            counts[method] = sum(encoding.counts)
            start = 0
            for item, target in pairs:
                end = start + item.sizes[0]
                observed = Counter()
                group_checks(item, encoding.assignment[start:end].tolist(), target, observed)
                self.assertEqual(observed["connected_groups"], observed["groups"])
                start = end
            if method == "adaptive":
                reconstruction_loss((atom_logits, bond_logits, encoding), targets, budget_weight=0).backward()
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.encoder.grouping.router.parameters()), 0)
            self.assertEqual(len(encoding.counts), 3)
        self.assertEqual(counts["structural"], counts["adaptive"])
        self.assertLess(counts["adaptive"], counts["full"])

    def test_checkpoint_resumes_to_same_parameters(self):
        data = {split: [graph_from_smiles(smiles, include_groups=True) for smiles in ("CCO", "CCC", "COC")]
                for split in ("train", "validation", "test")}
        settings = dict(seed=17, width=16, max_atoms=64, keep=0.6, learning_rate=0.001,
                        batch_size=3, atom_rate=0.25, bond_rate=0.15, budget_weight=0.1)
        with tempfile.TemporaryDirectory() as directory:
            resumed, continuous = (Path(directory) / name for name in ("resume", "continuous"))
            for folder in (resumed, continuous):
                folder.mkdir()
            device = torch.device("cpu")
            run_method("adaptive", data, settings, resumed, device, 1)
            result = run_method("adaptive", data, settings, resumed, device, 2)
            self.assertEqual(len(result["history"]), 2)
            run_method("adaptive", data, settings, continuous, device, 2)
            first, second = [torch.load(folder / "adaptive.pt", weights_only=True) for folder in (resumed, continuous)]
            for name in first["model"]:
                torch.testing.assert_close(first["model"][name], second["model"][name], rtol=0, atol=0)
            self.assertTrue((resumed / "adaptive.png").is_file())


if __name__ == "__main__":
    unittest.main()
