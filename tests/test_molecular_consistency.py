"""CPU tests for the objective applied to a packed two-stage model interface."""

import random
from types import SimpleNamespace
import unittest

import torch
from rdkit import Chem

from hnet_smiles.corpus import VOCAB
from hnet_smiles.molecular_consistency import (MODES, View, atom_subset, auxiliary_forward, boundary_probabilities,
                                              chunk_summary, co_membership, connected, hierarchy_stats, make_record,
                                              objective_terms, retention_guard, sequence_readouts)


class TinyPackedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = torch.nn.Embedding(VOCAB, 8)
        self.lm_head = torch.nn.Linear(8, VOCAB)
        self.outer = torch.nn.Linear(8, 1)
        self.inner = torch.nn.Linear(8, 1)

    def backbone(self, states, *, cu_seqlens, max_seqlen):
        del max_seqlen
        segments = states.split(cu_seqlens.diff().tolist())
        decoded = torch.cat([segment.cumsum(0) for segment in segments])
        outer = self.outer(states).squeeze(-1).sigmoid()
        # Keep deterministic sites so gradient tests isolate direct supervision
        # of the conditional probabilities, even when there is no hard gradient.
        mask = torch.cat([torch.arange(len(segment)) % 2 == 0 for segment in segments])
        inner = self.inner(states[mask]).squeeze(-1).sigmoid()
        inner_mask = torch.cat([torch.arange((len(segment) + 1) // 2) % 2 == 0 for segment in segments])

        def route(prob, sites):
            return SimpleNamespace(boundary_prob=torch.stack((1 - prob, prob), dim=-1), boundary_mask=sites)

        return decoded, [route(outer, mask), route(inner, inner_mask)]


class MolecularConsistencyTest(unittest.TestCase):
    def test_renumbered_views_preserve_reference_atom_indices_and_stereo(self):
        source = "C[C@H](O)CCl"
        record = make_record(source, random.Random(17))
        atoms = ["C", "C", "O", "C", "Cl"]
        for view in record.views:
            self.assertEqual(Chem.MolToSmiles(Chem.MolFromSmiles(view.smiles)),
                             Chem.MolToSmiles(Chem.MolFromSmiles(source)))
            for element, (start, stop) in zip(atoms, view.spans, strict=True):
                self.assertIn(element, view.smiles[start:stop])
        self.assertNotEqual(record.views[0].smiles, record.views[1].smiles)
        self.assertGreater(len(record.pairs), 0)
        self.assertGreaterEqual(record.graph_near_pairs, len(record.pairs))
        self.assertEqual(record.views[0].smiles, Chem.MolToSmiles(Chem.MolFromSmiles(source)))

    def test_atom_maps_are_removed_and_ring_atoms_keep_complete_lexemes(self):
        record = make_record("Clc1ccc([CH3:12])cc1", random.Random(41))
        for view in record.views:
            self.assertNotIn(":12", view.smiles)
            tokens = [view.smiles[start:stop] for start, stop in view.spans]
            self.assertIn("Cl", tokens)
            self.assertEqual(tokens.count("c"), 6)

    def test_interval_eligibility_and_hard_connectivity(self):
        record = make_record("CC(O)Cl", random.Random(19), max_pair_width=1)
        self.assertEqual(record.pairs, ())
        self.assertGreater(record.graph_near_pairs, 0)
        view = View("C.Cl", ((0, 1), (2, 4)))
        _, disconnected, measured = chunk_summary(view, (0, 0), [0])
        self.assertEqual(disconnected, [(0, 4)])
        self.assertEqual(measured["disconnected_chunks"], 1)
        _, disconnected, measured = chunk_summary(view, (0, 0), [0, 3, 4])
        self.assertEqual(disconnected, [])
        self.assertEqual(measured["split_atoms"], 1)
        branched = make_record("CC(C)Cl", random.Random(17))
        reference = branched.views[0]
        self.assertFalse(connected(atom_subset(reference.spans, reference.spans[2][0], reference.spans[3][1]),
                                   branched.adjacency))

    def test_disconnected_mass_and_completed_readout_use_exact_span(self):
        probabilities = torch.tensor([1., .1, .2, .3], requires_grad=True)
        decoded = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        view = View("C.C", ((0, 1), (2, 3)))
        loss, completed, stats = hierarchy_stats(probabilities, torch.tensor([0]), decoded, [view],
                                                  [SimpleNamespace(adjacency=(0, 0))], [0, 4], "cpu")
        self.assertAlmostEqual(stats["disconnected_span_mass"].item(), .56, places=5)
        self.assertAlmostEqual(loss.item(), .28, places=5)
        torch.testing.assert_close(completed[0], decoded[3])
        loss.backward()
        self.assertLess(probabilities.grad[2].item(), 0)
        self.assertEqual(probabilities.grad[1].item(), 0)

    def test_probability_uses_only_internal_positions_and_is_differentiable(self):
        first = torch.tensor([1., .1, .2, 1., .1, .8], requires_grad=True)
        second = torch.tensor([1., .3, 1., .9], requires_grad=True)
        outer_mask = torch.tensor([1, 0, 1, 1, 0, 1], dtype=torch.bool)
        inner_mask = torch.tensor([1, 0, 1, 1], dtype=torch.bool)
        routes = [SimpleNamespace(boundary_prob=torch.stack((1 - p, p), -1), boundary_mask=sites)
                  for p, sites in [(first, outer_mask), (second, inner_mask)]]
        levels, sites = boundary_probabilities(routes)
        self.assertEqual(sites[1].tolist(), [0, 3, 5])
        self.assertEqual(levels[1][1].item(), 0)
        self.assertEqual(levels[1][4].item(), 0)
        metadata = [(SimpleNamespace(pairs=(((0, 2), (0, 2)),)), (0, 3))]
        outer, _, count, agrees = co_membership(levels[0], sites[0], metadata, first.device, .5)
        inner, _, _, _ = co_membership(levels[1], sites[1], metadata, first.device, 1 / 6)
        self.assertAlmostEqual(outer.item(), .36, places=5)
        self.assertEqual((count, int(agrees)), (1, 1))
        (outer + inner).backward()
        self.assertGreater(first.grad[2].abs().item(), 0)
        self.assertGreater(second.grad[1].abs().item(), 0)
        self.assertEqual(first.grad[1].item(), 0)
        self.assertEqual(first.grad[4].item(), 0)

    def test_paired_objectives_and_sequence_only_readouts(self):
        torch.manual_seed(17)
        records = [make_record(text, random.Random(17)) for text in ("CCCO", "CC(C)O", "C[C@H](O)CCl")]
        initial = TinyPackedModel().state_dict()
        seen = []
        for mode in MODES:
            model = TinyPackedModel()
            model.load_state_dict(initial)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
            original, auxiliary, metrics = objective_terms(model, records, "cpu", mode=mode)
            seen.append(metrics["bytes"])
            self.assertTrue(torch.isfinite(original))
            self.assertTrue(torch.isfinite(auxiliary))
            if mode == "original":
                self.assertFalse(auxiliary.requires_grad)
            else:
                parameters = [model.embeddings.weight] if mode == "contrastive" else [
                    model.outer.weight, model.inner.weight]
                gradients = torch.autograd.grad(auxiliary, [*parameters, model.lm_head.weight],
                                                retain_graph=True, allow_unused=True)
                for gradient in gradients[:-1]:
                    self.assertGreater(gradient.norm().item(), 0)
                self.assertIsNone(gradients[-1])
            (original + .05 * auxiliary).backward()
            optimizer.step()
            self.assertFalse(torch.equal(model.lm_head.weight, initial["lm_head.weight"]))
        self.assertEqual(len(set(seen)), 1)
        model = TinyPackedModel().eval()
        loss, info = auxiliary_forward(model, records, "cpu", mode="membership")
        loss.backward()
        self.assertNotIn("contrastive", info)
        self.assertNotIn("coherence", info["stage_1"])
        self.assertGreater(info["stage_1"]["eligible_atom_pairs"], 0)
        self.assertGreater(model.outer.weight.grad.norm().item(), 0)
        self.assertGreater(model.inner.weight.grad.norm().item(), 0)
        pooled = sequence_readouts(model, ["CCO", "CC(C)O"], "cpu")
        self.assertEqual(set(pooled), {"final_byte", "stage_1_completed", "stage_2_completed"})
        self.assertTrue(all(value.shape == (2, 8) for value in pooled.values()))

    def test_neutral_retention_bounds_penalize_both_collapses(self):
        widths = torch.tensor([2, 5])
        for target in (.5, 1 / 6):
            neutral = (1 - target) ** widths.float()
            self.assertEqual(float(retention_guard(neutral, widths, target)), 0)
            self.assertGreater(float(retention_guard(torch.zeros(2), widths, target)), 0)
            self.assertGreater(float(retention_guard(torch.ones(2), widths, target)), 0)

    def test_common_diagnostics_report_soft_agreement_and_matched_sizes(self):
        examples = [make_record(text, random.Random(17)) for text in ("CCCO", "CCOC", "CCCl")]
        _, _, observations = objective_terms(TinyPackedModel().eval(), examples, "cpu", mode="original",
                                              diagnose=True)
        for stage in (observations["stage_1"], observations["stage_2"]):
            self.assertGreater(stage["eligible_atom_pairs"], 0)
            self.assertGreaterEqual(stage["consistency"], 0)
            self.assertGreaterEqual(stage["disconnected_span_mass"], 0)
            self.assertEqual(stage["chunks"], stage["matched_chunks"])
