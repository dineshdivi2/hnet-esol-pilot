import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hnet_smiles.corpus import BOS, EOS, VOCAB, packed
from hnet_smiles.train import FIXED_STRIDES_MILLI, fixed_boundary_mask, ratio_penalty, smoke_check, trace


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

    def test_fixed_routing_resets_at_bos_and_ignores_future_length(self):
        short = torch.tensor([0, 8, 13], dtype=torch.int32)
        extended = torch.tensor([0, 12, 17], dtype=torch.int32)
        for stride in FIXED_STRIDES_MILLI:
            before = fixed_boundary_mask(short, 13, stride)
            after = fixed_boundary_mask(extended, 17, stride)
            self.assertTrue(torch.equal(before[:8], after[:8]))
            self.assertTrue(torch.equal(before[8:], after[12:]))
            self.assertTrue(before[0] and before[8])
            self.assertEqual(before[:8].sum().item(), 1 + 7000 // stride)
            self.assertEqual(before[8:].sum().item(), 1 + 4000 // stride)

    def test_smoke_requires_a_prediction_gradient_at_each_router(self):
        model = torch.nn.Module()
        model.main_network = torch.nn.Module()
        model.main_network.routing_module = torch.nn.Linear(1, 1, bias=False)
        model.routing_module = torch.nn.Linear(1, 1, bias=False)
        first = model.routing_module.weight
        second = model.main_network.routing_module.weight
        active = 1

        def forward(_, ids, ends, length):
            logits = torch.zeros((len(ids), VOCAB))
            logits[:, 0] = first[0, 0] + active * second[0, 0]
            return logits, [None, None]

        with patch("hnet_smiles.train.DEVICE", "cpu"), patch("hnet_smiles.train.forward", forward):
            report = smoke_check(model, (2, 3), ["CCO", "CCCC"])
            self.assertEqual(len(report["router_gradient_l1_by_stage"]), 2)
            self.assertIsNone(first.grad)
            self.assertIsNone(second.grad)
            active = 0
            with self.assertRaisesRegex(RuntimeError, "stage 2"):
                smoke_check(model, (2, 3), ["CCO", "CCCC"])


if __name__ == "__main__":
    unittest.main()
