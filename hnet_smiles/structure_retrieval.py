"""Build evaluation-only alternate-SMILES queries with same-formula hard negatives."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
import torch
from torch.nn import functional as F

from mol_reconstruction.data import write_json
from .continuation import MANIFEST_SHA
from .downstream import alternate_pairs


def describe(text):
    molecule = Chem.MolFromSmiles(text)
    if molecule is None:
        raise ValueError(f"Invalid frozen SMILES: {text}")
    formula = rdMolDescriptors.CalcMolFormula(molecule, separateIsotopes=True)
    components = len(Chem.GetMolFrags(molecule))
    Chem.RemoveStereochemistry(molecule)
    return (formula, components), Chem.MolToSmiles(molecule, isomericSmiles=True)


def byte_histogram(texts):
    return torch.stack([torch.bincount(torch.tensor(list(text.encode())), minlength=256)
                        for text in texts]).float()


def queries_for(smiles, max_negatives=4, min_similarity=.95):
    if max_negatives < 1 or not 0 <= min_similarity <= 1:
        raise ValueError("Expected at least one negative and a cosine cutoff in [0, 1]")
    buckets = defaultdict(list)
    graph = {}
    for text in sorted(set(smiles)):
        family, graph[text] = describe(text)
        buckets[family].append(text)
    queries = []
    for (formula, _), candidates in sorted(buckets.items()):
        eligible = [text for text in candidates if any(graph[other] != graph[text] for other in candidates)]
        if not eligible:
            continue
        pairs = alternate_pairs(eligible, limit=len(eligible), minimum=0)
        if not pairs:
            continue
        counts = F.normalize(byte_histogram(candidates), dim=-1)
        similarities_by_query = F.normalize(byte_histogram([p["alternate"] for p in pairs]), dim=-1) @ counts.T
        candidate_index = {text: index for index, text in enumerate(candidates)}
        for pair, similarities in zip(pairs, similarities_by_query, strict=True):
            canonical = pair["canonical"]
            negatives = [(other, float(score)) for other, score in zip(candidates, similarities, strict=True)
                         if graph[other] != graph[canonical] and float(score) >= min_similarity]
            negatives = sorted(negatives, key=lambda row: (-row[1], row[0]))[:max_negatives]
            if negatives:
                queries.append(pair | {"formula": formula, "negatives": [other for other, _ in negatives],
                                       "positive_histogram_cosine": float(similarities[candidate_index[canonical]]),
                                       "negative_histogram_cosines": [score for _, score in negatives]})
    return queries


def score_queries(queries, representations):
    """Score each query against its own gallery, counting a tie against the positive."""
    ranks = []
    for query in queries:
        gallery = [query["canonical"], *query["negatives"]]
        candidate = torch.stack([representations[text] for text in gallery]).float()
        embedding = representations[query["alternate"]].float()
        scores = F.cosine_similarity(candidate, embedding[None, :])
        ranks.append(1 + int((scores[1:] >= scores[0]).sum()))
    if not ranks:
        raise ValueError("No eligible hard-negative queries")
    return dict(queries=len(ranks), top1=sum(rank == 1 for rank in ranks) / len(ranks),
                mean_reciprocal_rank=sum(1 / rank for rank in ranks) / len(ranks),
                random_top1=sum(1 / (1 + len(row["negatives"])) for row in queries) / len(ranks))


def histogram_score(queries):
    texts = sorted({text for row in queries for text in (row["canonical"], row["alternate"], *row["negatives"])})
    return score_queries(queries, dict(zip(texts, byte_histogram(texts), strict=True)))


def prepare(manifest, output, split="validation", max_negatives=4, min_similarity=.95):
    raw = manifest.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != MANIFEST_SHA:
        raise ValueError("Expected the frozen ChEMBL 100K manifest")
    rows = json.loads(raw)["splits"]
    smiles = [row["smiles"] for row in rows[split]]
    if set(smiles).intersection(row["smiles"] for row in rows["train"]):
        raise ValueError("Retrieval split shares molecular identities with training")
    queries = queries_for(smiles, max_negatives, min_similarity)
    near_tie = [row for row in queries if max(row["negative_histogram_cosines"])
                >= row["positive_histogram_cosine"] - .01]
    report = dict(manifest_sha256=digest, rdkit=rdBase.rdkitVersion, split=split, source_molecules=len(smiles),
                  max_negatives=max_negatives, min_histogram_cosine=min_similarity,
                  near_tie_max_positive_gap=.01, byte_histogram=histogram_score(queries),
                  near_tie_byte_histogram=histogram_score(near_tie) if near_tie else None, queries=queries)
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    report = prepare(args.manifest, args.output, args.split)
    print(json.dumps(report["byte_histogram"], indent=2))


if __name__ == "__main__":
    main()
