import unittest

import torch

from hnet_smiles.structure_retrieval import describe, queries_for, score_queries


class StructuralRetrievalTest(unittest.TestCase):
    def test_smiles_variants_keep_connectivity_and_isomers_differ(self):
        self.assertEqual(describe("CCO"), describe("OCC"))
        self.assertEqual(describe("CCO")[0], describe("COC")[0])
        self.assertNotEqual(describe("CCO")[1], describe("COC")[1])
        self.assertEqual(describe("F[C@H](Cl)Br"), describe("F[C@@H](Cl)Br"))
        queries = queries_for(["CCO", "COC", "CCN"], min_similarity=0)
        self.assertTrue(queries)
        for row in queries:
            self.assertEqual(describe(row["canonical"]), describe(row["alternate"]))
            for negative in row["negatives"]:
                self.assertEqual(describe(row["canonical"])[0], describe(negative)[0])
                self.assertNotEqual(describe(row["canonical"])[1], describe(negative)[1])

    def test_histogram_ties_count_against_the_positive(self):
        query = dict(canonical="CCO", alternate="OCC", negatives=["COC"])
        vectors = {text: torch.tensor([2., 1.]) for text in ("CCO", "OCC", "COC")}
        scores = score_queries([query], vectors)
        self.assertEqual(scores["top1"], 0)
        self.assertEqual(scores["mean_reciprocal_rank"], 0.5)
        self.assertEqual(scores["random_top1"], 0.5)
