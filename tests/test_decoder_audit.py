import math
import unittest
from types import SimpleNamespace

import torch

from hnet_smiles.decoder_audit import ByteMetrics, native_logits, token_categories, zero_dechunk
from hnet_smiles.hierarchical_probe import add_structure_labels, native_margin, pooled_mean


class NativeToy(torch.nn.Module):
    def forward(self, ids, mask=None):
        logits = ids.float().unsqueeze(-1)
        return SimpleNamespace(logits=logits)


class DecoderAuditTests(unittest.TestCase):
    def test_native_padded_removes_padding_from_score_inputs(self):
        texts = ["CCO", "CC(=O)O"]
        model = NativeToy()
        device = torch.device("cpu")
        singleton = native_logits(model, texts, device, "native_singleton")
        padded = native_logits(model, texts, device, "native_right_padded")
        self.assertEqual([len(tensor) for tensor in padded], [4, 8])
        for expected, actual in zip(singleton, padded, strict=True):
            torch.testing.assert_close(actual, expected)

    def test_phase_ablation_zeroes_only_target_module_and_is_removed(self):
        first, second = torch.nn.Identity(), torch.nn.Identity()
        model = SimpleNamespace(backbone=SimpleNamespace(dechunk_layer=first,
                                                        main_network=SimpleNamespace(dechunk_layer=second)))
        value = torch.ones(2)
        with zero_dechunk(model, 2):
            torch.testing.assert_close(first(value), value)
            torch.testing.assert_close(second(value), torch.zeros_like(value))
        torch.testing.assert_close(second(value), value)

    def test_byte_metrics_exclude_eos_from_overall_bpb(self):
        text = "C1C(=O)C1"
        labels = token_categories(text)
        self.assertEqual(len(labels), len(text) + 1)
        self.assertEqual(labels.count("ring"), 2)
        self.assertEqual(labels[-1], "eos")
        scores = ByteMetrics()
        scores.add(torch.tensor([math.log(2)] * len(text) + [100]),
                   torch.tensor([True] * len(text) + [False]), labels)
        self.assertAlmostEqual(scores.result()["bits_per_byte"], 1.0, places=5)
        self.assertEqual(scores.result()["byte_accuracy"], 1.0)

    def test_hierarchy_pooling_excludes_bos_except_single_position(self):
        rows = torch.tensor([[100.0], [4.0], [8.0], [10.0], [40.0], [6.0]])
        ends = torch.tensor([0, 3, 4, 6], dtype=torch.int32)
        torch.testing.assert_close(pooled_mean(rows, ends).flatten(), torch.tensor([6.0, 10.0, 6.0]))

    def test_native_binary_margin_reproduces_logit_difference(self):
        torch.manual_seed(17)
        model = SimpleNamespace(lm_head=torch.nn.Linear(4, 258))
        value = torch.randn(6, 4)
        weight, bias = native_margin(model)
        logits = model.lm_head(value)
        torch.testing.assert_close(value @ weight + bias, logits[:, ord("1")] - logits[:, ord("0")])

    def test_graph_probe_labels_preserve_property_label(self):
        example = {"smiles": "CC(=O)c1ccccc1", "labels": {"p_np": 1}}
        labeled = add_structure_labels({name: [example] for name in ("train", "validation", "test")})
        self.assertEqual(labeled["test"][0]["labels"],
                         dict(p_np=1, aromatic_ring_present=1, two_or_more_rings=0, carbonyl_present=1))
        self.assertEqual(example["labels"], {"p_np": 1})


if __name__ == "__main__":
    unittest.main()
