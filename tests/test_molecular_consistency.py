"""CPU tests for the objective applied to a packed two-stage model interface."""

import random
from types import SimpleNamespace
import unittest

import torch
from rdkit import Chem

from hnet_smiles.consistency_experiment import evaluate_views, train_step, training_schedule
from hnet_smiles.corpus import VOCAB
from hnet_smiles.molecular_consistency import (MODES, View, atom_subset, auxiliary_forward, boundary_probabilities,
                                              chunk_summary, co_membership, connected, hierarchy_stats, make_record,
                                              sequence_readouts)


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
        outer, count, agrees = co_membership(levels[0], sites[0], metadata, first.device)
        inner, _, _ = co_membership(levels[1], sites[1], metadata, first.device)
        self.assertAlmostEqual(outer.item(), .36, places=5)
        self.assertEqual((count, int(agrees)), (1, 1))
        (outer + inner).backward()
        self.assertGreater(first.grad[2].abs().item(), 0)
        self.assertGreater(second.grad[1].abs().item(), 0)
        self.assertEqual(first.grad[1].item(), 0)
        self.assertEqual(first.grad[4].item(), 0)

    def test_paired_objectives_and_sequence_only_readouts(self):
        torch.manual_seed(17)
        records = [make_record(text, random.Random(17)) for text in ("CCCO", "CC(C)O", "CCN")]
        initial = TinyPackedModel().state_dict()
        seen = []
        for mode in MODES:
            model = TinyPackedModel()
            model.load_state_dict(initial)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
            step = train_step(model, optimizer, records, "cpu", mode, 1, [.0003])
            seen.append(step["bytes"])
            self.assertTrue(step["grad_norm"] > 0)
        self.assertEqual(len(set(seen)), 1)
        model = TinyPackedModel().eval()
        loss, info = auxiliary_forward(model, records, "cpu", mode="hierarchy", weights=(0, 0, 1, 1, 0))
        loss.backward()
        self.assertEqual(int(info["hard_negative_anchors"]), 2)
        self.assertGreater(info["stage_1"]["eligible_atom_pairs"], 0)
        self.assertGreater(model.outer.weight.grad.norm().item(), 0)
        self.assertGreater(model.inner.weight.grad.norm().item(), 0)
        pooled = sequence_readouts(model, ["CCO", "CC(C)O"], "cpu")
        self.assertEqual(set(pooled), {"final_byte", "stage_1_completed", "stage_2_completed"})
        self.assertTrue(all(value.shape == (2, 8) for value in pooled.values()))

    def test_schedule_deterministic_and_forces_real_hard_negatives(self):
        pool = ["CCCO", "CC(C)O", "CCN", "CCCN", "CCCCO", "CCC(C)O", "CCCCl", "CCCl", "CCBr", "CCOC"]
        one, count = training_schedule(pool, updates=2, width=2, pool_size=len(pool))
        two, _ = training_schedule(pool, updates=2, width=2, pool_size=len(pool))
        self.assertEqual(one, two)
        self.assertGreaterEqual(count, 1)
        for left, right in one:
            self.assertEqual(left.formula, right.formula)
            self.assertNotEqual(left.connectivity, right.connectivity)

    def test_validation_reports_soft_agreement_and_span_mass(self):
        queries = [dict(canonical="CCCO", alternate="OCCC", negatives=["CCOC"],
                        positive_histogram_cosine=1., negative_histogram_cosines=[1.])]
        examples = [make_record(text, random.Random(17)) for text in ("CCCO", "CCOC", "CCCl")]
        observations = evaluate_views(TinyPackedModel(), queries, examples, "cpu", None)
        self.assertEqual(observations["retrieval"]["final_byte"]["near_tie"]["queries"], 1)
        for stage in observations["routing_coherence"]:
            self.assertGreater(stage["eligible_atom_pairs"], 0)
            self.assertGreaterEqual(stage["co_membership_mse"], 0)
            self.assertGreaterEqual(stage["soft_disconnected_span_mass"], 0)
