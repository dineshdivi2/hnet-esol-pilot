import unittest
from types import SimpleNamespace

import torch

from hnet_smiles.corpus import BOS, EOS, packed
from hnet_smiles.train import ratio_penalty, trace


class HNetSmilesTests(unittest.TestCase):
    def test_packed_targets_stop_and_restart_at_each_molecule(self):
        ids, labels, offsets, longest = packed(["CO", "CCC"], "cpu")
        self.assertEqual(ids.tolist(), [BOS, 67, 79, BOS, 67, 67, 67])
        self.assertEqual(labels.tolist(), [67, 79, EOS, 67, 67, 67, EOS])
        self.assertEqual(offsets.tolist(), [0, 3, 7])
        self.assertEqual(longest, 4)

    def test_nested_boundaries_map_back_to_original_offsets(self):
        first = SimpleNamespace(boundary_mask=torch.tensor([1, 0, 1, 1, 1, 0, 1], dtype=torch.bool))
        second = SimpleNamespace(boundary_mask=torch.tensor([1, 0, 1, 0, 1], dtype=torch.bool))
        self.assertEqual(list(trace(["CO", "CCC"], [first, second])),
                         [[[0, 2], [0]], [[0, 1, 3], [0, 3]]])

    def test_ratio_loss_penalizes_undershooting_keep_fraction(self):
        probability = torch.tensor([0.8, 0.3, 0.2, 0.4], requires_grad=True)
        route = SimpleNamespace(boundary_mask=torch.tensor([1, 0, 0, 0], dtype=torch.bool),
                                boundary_prob=torch.stack((1 - probability, probability), dim=-1))
        ratio_penalty([route], (2,)).backward()
        self.assertTrue((probability.grad < 0).all())


if __name__ == "__main__":
    unittest.main()
