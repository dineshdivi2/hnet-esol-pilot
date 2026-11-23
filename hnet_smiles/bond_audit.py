"""Evaluate SMILES chunks against notation and RDKit graph connectivity."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import random
import re

from rdkit import Chem, rdBase

from .boundary_audit import balanced, cuts_from_starts, lex

PATTERNS = {
    "carbonyl": "[CX3]=[OX1]",
    "carboxyl": "[CX3](=[OX1])[OX2H1,O-]",
    "nitrile": "[CX2]#[NX1]",
    "trifluoromethyl": "[CX4](F)(F)F",
}
QUERIES = {name: Chem.MolFromSmarts(pattern) for name, pattern in PATTERNS.items()}
ATOM_SYMBOL = re.compile(r"(?:\[\d*)?(Br|Cl|[A-Z][a-z]?|se|as|[a-z*])")


@dataclass(frozen=True)
class Bond:
    atoms: tuple
    order: str
    syntax: str
    notation: tuple


@dataclass(frozen=True)
class Profile:
    atoms: tuple
    tokens: tuple
    atom_gap_positions: frozenset
    bonds: tuple
    disconnected_neighbors: tuple
    motifs: tuple


@lru_cache(maxsize=2048)
def profile(smiles):
    tokens = lex(smiles)
    options = Chem.SmilesParserParams()
    options.removeHs = False
    mol = Chem.MolFromSmiles(smiles, options)
    if mol is None:
        raise ValueError(f"RDKit rejected {smiles}")

    atom_spans, bonds, rings, branches = [], {}, {}, []
    current = None
    pending = ()
    for start, end, kind in tokens:
        token = smiles[start:end]
        if kind == "atom":
            index = len(atom_spans)
            atom_spans.append((start, end))
            rd_atom = mol.GetAtomWithIdx(index)
            match = ATOM_SYMBOL.match(token)
            if not match or match[1].capitalize() != rd_atom.GetSymbol():
                raise ValueError(f"Atom index mapping failed for {smiles} at {token}")
            if current is not None:
                syntax = "adjacent" if index == current + 1 else "branch_return"
                bonds[(current, index)] = (syntax, pending)
            current, pending = index, ()
        elif kind == "bond":
            pending += ((start, end),)
        elif kind == "branch":
            if token == "(":
                branches.append(current)
            else:
                current = branches.pop()
        elif kind == "ring":
            # %01 and 1 name the same ring number.
            label = int(token.lstrip("%"))
            if label in rings:
                earlier, earlier_notation = rings.pop(label)
                bonds[tuple(sorted((earlier, current)))] = ("ring_closure", earlier_notation + pending)
            else:
                rings[label] = current, pending
            pending = ()
        else:
            current, pending = None, ()

    molecular_edges = {tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))): bond
                       for bond in mol.GetBonds()}
    if len(atom_spans) != mol.GetNumAtoms() or molecular_edges.keys() != bonds.keys() or rings or branches:
        raise ValueError(f"Token traversal does not match the RDKit graph for {smiles}")
    bond_profiles = tuple(
        Bond(pair, str(bond.GetBondType()).lower(), bonds[pair][0], bonds[pair][1])
        for pair, bond in molecular_edges.items()
    )
    disconnected = tuple((i, i + 1) for i in range(len(atom_spans) - 1)
                         if (i, i + 1) not in molecular_edges)
    motifs = [(name, match) for name, query in QUERIES.items()
              for match in mol.GetSubstructMatches(query)]
    motifs.extend(("aromatic_ring", tuple(ring)) for ring in mol.GetRingInfo().AtomRings()
                  if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring))
    internal = frozenset(i for a, b in atom_spans for i in range(a + 1, b))
    return Profile(tuple(atom_spans), tuple(tokens), internal, bond_profiles, disconnected, tuple(motifs))


def record_pair(counts, label, first, second):
    counts[f"{label}/total"] += 1
    if first < 0 or second < 0:
        counts[f"{label}/split_atom"] += 1
    elif first == second:
        counts[f"{label}/same_chunk"] += 1
    else:
        counts[f"{label}/different_chunks"] += 1


def measure(molecule, cuts):
    cuts = sorted(cuts)
    positions = set(cuts)
    counts = Counter(chunks=len(cuts) + 1, cuts=len(cuts),
                     atom_internal_cuts=len(positions & molecule.atom_gap_positions))
    assignments = []
    for start, end in molecule.atoms:
        first = bisect_right(cuts, start)
        last = bisect_right(cuts, end - 1)
        assignments.append(first if first == last else -1)
    counts["atoms"] = len(assignments)
    counts["split_atoms"] = assignments.count(-1)
    for start, end, kind in molecule.tokens:
        if kind in ("bond", "branch", "ring"):
            counts[f"token/{kind}/total"] += 1
            counts[f"token/{kind}/cut_before"] += start in positions
            counts[f"token/{kind}/cut_after"] += end in positions
            counts[f"token/{kind}/cut_inside"] += any(i in positions for i in range(start + 1, end))

    for bond in molecule.bonds:
        a, b = bond.atoms
        explicit = "explicit" if bond.notation else "implicit"
        adjacency = "consecutive" if b == a + 1 else "nonconsecutive"
        labels = ("graph_bond/all", f"graph_bond/{bond.order}", f"notation/{explicit}",
                  f"notation/{bond.order}/{explicit}", f"traversal/{bond.syntax}",
                  f"text_order/{adjacency}", f"text_order/{adjacency}/{bond.order}")
        for label in labels:
            record_pair(counts, label, assignments[a], assignments[b])
        if b == a + 1 and bond.syntax != "ring_closure":
            start, end = molecule.atoms[a][1], molecule.atoms[b][0]
            label = f"local_gap/{bond.order}/{explicit}"
            counts[f"{label}/total"] += 1
            counts[f"{label}/has_cut"] += any(i in positions for i in range(start, end + 1))
        if bond.notation:
            counts["explicit_symbol/total"] += 1
            counts["explicit_symbol/touched"] += any(
                i in positions for a, b in bond.notation for i in range(a, b + 1)
            )

    for a, b in molecule.disconnected_neighbors:
        record_pair(counts, "consecutive_nonbonded", assignments[a], assignments[b])
    for name, atoms in molecule.motifs:
        group_ids = {assignments[i] for i in atoms}
        label = f"substructure/{name}"
        counts[f"{label}/total"] += 1
        counts[f"{label}/same_chunk"] += len(group_ids) == 1 and -1 not in group_ids
    return counts


def audit(rows, draws=16, seed=71, examples=3):
    rng = random.Random(seed)
    counts = defaultdict(Counter)
    stage_sizes = Counter()
    sample = []
    for row in rows:
        smiles = row["smiles"]
        molecule = profile(smiles)
        key = row["variant"], row["stage"]
        stage_sizes[key] += 1
        cuts = row["observed"]["cuts"]
        gaps = row["available_cuts"]
        if not set(cuts) <= set(gaps):
            raise ValueError(f"Observed cuts fall outside eligible positions for {smiles}")
        fixed = balanced(gaps, len(cuts))
        observed = measure(molecule, cuts)
        counts[key, "observed"].update(observed)
        counts[key, "matched_fixed"].update(measure(molecule, fixed))
        for _ in range(draws):
            random_cuts = rng.sample(gaps, len(cuts))
            counts[key, "matched_random"].update(measure(molecule, random_cuts))
        if stage_sizes[key] <= examples:
            edges = [0, *cuts, len(smiles)]
            sample.append(dict(variant=key[0], stage=key[1], smiles=smiles,
                               cuts=cuts, chunks=[smiles[a:b] for a, b in zip(edges, edges[1:])],
                               separated_bonds=observed["graph_bond/all/different_chunks"],
                               split_atoms=observed["split_atoms"]))
    report = {}
    for (name, stage), size in sorted(stage_sizes.items()):
        metrics = {}
        for method in ("observed", "matched_fixed", "matched_random"):
            divisor = draws if method == "matched_random" else 1
            metrics[method] = {k: (v / divisor if divisor > 1 else v)
                               for k, v in sorted(counts[(name, stage), method].items())}
        report.setdefault(name, {})[str(stage)] = dict(molecules=size, methods=metrics)
    return dict(rdkit=rdBase.rdkitVersion, draws=draws, seed=seed, variants=report, examples=sample)


def rows_from_examples(variant, examples):
    for entry in examples:
        smiles = entry["smiles"]
        gaps = list(range(1, len(smiles)))
        for stage, starts in enumerate(entry["starts_including_bos"], start=1):
            cuts = cuts_from_starts(starts, len(smiles))
            yield dict(variant=variant, stage=stage, smiles=smiles, available_cuts=gaps,
                       observed=dict(cuts=cuts))
            gaps = cuts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boundaries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=16)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("Use at least one random draw.")
    source = args.boundaries.read_bytes()
    data = gzip.decompress(source) if args.boundaries.suffix == ".gz" else source
    report = audit((json.loads(line) for line in data.splitlines()), args.draws)
    report["boundaries_sha256"] = hashlib.sha256(data).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {sum(s['molecules'] for v in report['variants'].values() for s in v.values())} molecule-stage records.")


if __name__ == "__main__":
    main()
