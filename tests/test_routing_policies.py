"""Numerical routing tests. JAX is an optional experiment dependency."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("jax"), "JAX experiment dependencies not installed")
class RoutingPolicyTests(unittest.TestCase):
    def test_prefix_mask_matches_atoms_and_does_not_look_ahead(self):
        from hnet_smiles.routing_policies import prefix_atom_cuts, validate_atom_cuts

        full = "ClC[C@H](Br)[nH]"
        streamed = prefix_atom_cuts(full)
        validate_atom_cuts(full, streamed)
        self.assertTrue(streamed[2])
        self.assertTrue(streamed[11])
        for end in range(len(full) + 1):
            self.assertEqual(streamed[:end + 1].tolist(), prefix_atom_cuts(full[:end]).tolist())

    def test_offline_preserves_count_and_masks_when_feasible(self):
        import jax.numpy as jnp
        from hnet_smiles.routing_policies import selector

        probability = jnp.asarray([[0., 0.9, 0.1, 0.8, 0.2, 0.1, 0.4, 0.]])
        valid = jnp.asarray([[True] * 7 + [False]])
        starts = jnp.arange(8)[None, :]
        inside = (starts == 1)
        noise = starts.astype("float32") / 8
        for name in ("fixed", "random", "atom"):
            rule = selector(name, inside, noise, 0.5, True)
            _, selected = rule(probability, valid, starts)
            self.assertEqual(int(selected.sum()), 2)
            self.assertFalse(bool(selected[0, 7]))
            self.assertFalse(bool(selected[0, 0]))
            if name == "atom":
                self.assertFalse(bool(selected[0, 1]))


if __name__ == "__main__":
    unittest.main()
