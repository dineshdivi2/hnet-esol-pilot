import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("jax") and importlib.util.find_spec("optax"),
                     "JAX pilot dependencies not installed")
class SerializationPilotTests(unittest.TestCase):
    def test_schedule_is_paired_and_preserves_molecule_identity(self):
        from rdkit import Chem
        from hnet_smiles.serialization_pilot import schedule

        molecules = [Chem.MolToSmiles(Chem.MolFromSmiles(text), isomericSmiles=True)
                     for text in ("CC(C)O", "N[C@@H](C)O", "Cc1ccccc1", "O=C(O)C(F)(F)F")]
        canonical, _ = schedule(molecules, 17, 1, "canonical")
        augmented, changed = schedule(molecules, 17, 1, "augmented")
        recovered = [Chem.MolToSmiles(Chem.MolFromSmiles(text), isomericSmiles=True) for text in augmented]
        self.assertEqual(canonical, recovered)
        self.assertEqual((augmented, changed), schedule(molecules, 17, 1, "augmented"))
        self.assertGreater(changed, 0)

    def test_manifest_rejects_scaffold_overlap(self):
        from hnet_smiles.serialization_pilot import load_manifest

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps({"splits": {"train": [{"smiles": "CC", "group": "same"}],
                "validation": [{"smiles": "CO", "group": "same"}], "test": []}}))
            with self.assertRaisesRegex(ValueError, "Cross-split overlap in group"):
                load_manifest(path)

    def test_validation_masks_mark_target_bytes(self):
        from hnet_smiles.serialization_pilot import STRATA, tensor_batches

        smiles = "O=C(O)c1ccccc1"
        _, _, mask = next(tensor_batches([smiles], 2, masks=True))
        for group, expected in (("aromatic_atom", 6), ("ring_label", 2),
                                ("carbonyl", 2), ("carboxyl", 3)):
            self.assertEqual(int(mask[0, STRATA.index(group)].sum()), expected)
        self.assertFalse(mask[1].any())


if __name__ == "__main__":
    unittest.main()
