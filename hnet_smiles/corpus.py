"""Canonical molecules, deterministic scaffold splits, and packed raw-byte examples."""

import csv
import hashlib
import io
import random
from collections import defaultdict

import torch
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

BOS, EOS, VOCAB = 256, 257, 258
SPLITS = ("train", "validation", "test")


def manifest(sources):
    identities, hashes, invalid = defaultdict(set), {}, {}
    for name, raw in sources:
        hashes[name] = hashlib.sha256(raw).hexdigest()
        invalid[name] = 0
        rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        for row in rows:
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is None or not mol.GetNumAtoms():
                invalid[name] += 1
                continue
            identities[Chem.MolToSmiles(mol, isomericSmiles=True)].add(name)
    groups = defaultdict(list)
    for smiles, origins in sorted(identities.items()):
        mol = Chem.MolFromSmiles(smiles)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        group = ("scaffold:" + scaffold if scaffold else
                 "acyclic:" + Chem.MolToSmiles(mol, isomericSmiles=False))
        groups[group].append({"smiles": smiles, "sources": sorted(origins), "group": group})
    splits = {name: [] for name in SPLITS}
    for _, rows in sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0])):
        if len(splits["train"]) + len(rows) <= int(0.8 * len(identities)):
            key = "train"
        elif len(splits["train"]) + len(splits["validation"]) + len(rows) <= int(0.9 * len(identities)):
            key = "validation"
        else:
            key = "test"
        splits[key].extend(rows)
    if not all(splits.values()):
        raise ValueError("Need three nonempty scaffold splits.")
    return dict(version=1, rdkit=rdBase.rdkitVersion, source_sha256=hashes, invalid_rows=invalid, splits=splits)


def packed(records, device):
    inputs, targets, ends = [], [], [0]
    for smiles in records:
        raw = list(smiles.encode("utf-8"))
        if not raw:
            raise ValueError("Empty SMILES cannot form a packed record.")
        inputs.extend([BOS, *raw])
        targets.extend([*raw, EOS])
        ends.append(len(inputs))
    if not inputs:
        raise ValueError("Empty packed batch.")
    return (torch.tensor(inputs, dtype=torch.long, device=device),
            torch.tensor(targets, dtype=torch.long, device=device),
            torch.tensor(ends, dtype=torch.int32, device=device),
            max(b - a for a, b in zip(ends, ends[1:])))


def batches(records, size, seed=None):
    order = list(records)
    if seed is not None:
        random.Random(seed).shuffle(order)
    for start in range(0, len(order), size):
        yield order[start:start + size]
