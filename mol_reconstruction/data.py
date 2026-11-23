"""Dataset manifests, graph features, and leakage-safe batch corruption."""

import csv
import hashlib
import io
import json
from collections import defaultdict
from dataclasses import dataclass, fields, replace
from pathlib import Path
from urllib.request import urlopen

import torch
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

from profile_entities import DATASETS, DATA_URL, group_definitions


BOND_TYPES = (None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
# Element minus one, charge offset by five, aromatic flag, explicit H count, and no-implicit-H flag.
ATOM_CLASSES = (118, 11, 2, 9, 2)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def atom_features(atom):
    return (atom.GetAtomicNum() - 1, atom.GetFormalCharge() + 5, int(atom.GetIsAromatic()),
            atom.GetNumExplicitHs(), int(atom.GetNoImplicit()))


def dataset_sources(data_dir):
    for name, filename in DATASETS.items():
        path = Path(data_dir) / filename if data_dir else None
        if path is not None:
            raw = path.read_bytes()
        else:
            with urlopen(DATA_URL + filename, timeout=30) as response:
                raw = response.read()
        yield name, raw


def prepare_manifest(sources, max_atoms=64):
    """Each source is (name, CSV bytes) and only needs a smiles column."""
    canonical = defaultdict(set)
    fingerprints, excluded = {}, defaultdict(int)
    for source, raw in sources:
        if source in fingerprints:
            raise ValueError(f"Duplicate dataset name: {source}")
        fingerprints[source] = hashlib.sha256(raw).hexdigest()
        rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        if "smiles" not in (rows.fieldnames or ()):
            raise ValueError(f"Missing smiles column in {source}.")
        for row in rows:
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is None or not 1 <= mol.GetNumAtoms() <= max_atoms:
                excluded[source] += 1
                continue
            if any(b.GetBondType() not in BOND_TYPES[1:] for b in mol.GetBonds()) or any(
                any(not 0 <= value < limit for value, limit in zip(atom_features(atom), ATOM_CLASSES))
                for atom in mol.GetAtoms()
            ):
                excluded[source] += 1
                continue
            canonical[Chem.MolToSmiles(mol, isomericSmiles=True)].add(source)

    groups = defaultdict(list)
    for smiles, origins in sorted(canonical.items()):
        mol = Chem.MolFromSmiles(smiles)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        # Acyclic structures have no Murcko scaffold. Keep their stereoisomers together.
        group = f"scaffold:{scaffold}" if scaffold else f"acyclic:{Chem.MolToSmiles(mol, isomericSmiles=False)}"
        groups[group].append({"smiles": smiles, "sources": sorted(origins), "split_group": group})

    splits = {"train": [], "validation": [], "test": []}
    train_cut, valid_cut = int(0.8 * len(canonical)), int(0.9 * len(canonical))
    for _, group in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        if len(splits["train"]) + len(group) <= train_cut:
            split = "train"
        elif len(splits["train"]) + len(splits["validation"]) + len(group) <= valid_cut:
            split = "validation"
        else:
            split = "test"
        splits[split].extend(group)
    if not all(splits.values()):
        raise ValueError("Need enough distinct scaffold groups for three nonempty splits.")
    return {"version": 1, "rdkit": rdBase.rdkitVersion, "max_atoms": max_atoms,
            "source_sha256": fingerprints, "excluded_rows": dict(excluded), "splits": splits}


@dataclass(frozen=True)
class Graph:
    smiles: str
    atoms: torch.Tensor
    pairs: torch.Tensor
    bonds: torch.Tensor
    atom_annotations: tuple
    bond_annotations: tuple
    groups: dict


def graph_from_smiles(smiles, include_groups=False):
    mol = Chem.MolFromSmiles(smiles)
    n = mol.GetNumAtoms()
    bonds = torch.zeros((n, n), dtype=torch.long)
    bond_annotations = []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bonds[a, b] = bonds[b, a] = BOND_TYPES.index(bond.GetBondType())
        bond_annotations.append((a, b, int(bond.GetStereo()), tuple(bond.GetStereoAtoms()), int(bond.GetBondDir())))
    pairs = torch.triu_indices(n, n, offset=1)
    groups = {}
    if include_groups:
        brics, preserved, conjugated = group_definitions(mol)
        groups = {"rings": mol.GetRingInfo().AtomRings(), "brics": brics,
                  "conjugation_preserving": preserved, "conjugated": conjugated}
    return Graph(smiles, torch.tensor([atom_features(a) for a in mol.GetAtoms()]), pairs,
                 bonds[pairs[0], pairs[1]], tuple((a.GetIsotope(), int(a.GetChiralTag())) for a in mol.GetAtoms()),
                 tuple(bond_annotations), groups)


class Components:
    def __init__(self, count):
        self.parents = list(range(count))

    def root(self, node):
        while node != self.parents[node]:
            self.parents[node] = self.parents[self.parents[node]]
            node = self.parents[node]
        return node

    def join(self, first, second):
        first, second = self.root(first), self.root(second)
        if first == second:
            return False
        self.parents[second] = first
        return True


def structural_forest(count, edges, types):
    degree = torch.bincount(edges.flatten(), minlength=count)
    priority = types.to(torch.float32) * 10 - degree[edges].sum(0).float() / max(count, 1)
    components = Components(count)
    selected = [i for i in priority.argsort(descending=True, stable=True).tolist()
                if components.join(int(edges[0, i]), int(edges[1, i]))]
    return edges[:, selected], types[selected], priority[selected]


@dataclass(frozen=True)
class Visible:
    atoms: torch.Tensor
    atom_mask: torch.Tensor
    slots: torch.Tensor
    edges: torch.Tensor
    edge_types: torch.Tensor
    forest: torch.Tensor
    forest_types: torch.Tensor
    priority: torch.Tensor
    queries: torch.Tensor
    sizes: tuple

    def to(self, device):
        return replace(self, **{field.name: getattr(self, field.name).to(device)
                                for field in fields(self) if field.name != "sizes"})


@dataclass(frozen=True)
class Target:
    atoms: torch.Tensor
    bonds: torch.Tensor
    graph: Graph
    order: torch.Tensor


def corrupt(graph, seed, atom_rate=0.25, bond_rate=0.15, masks=None):
    rng = torch.Generator().manual_seed(seed)
    n = len(graph.atoms)
    order = torch.randperm(n, generator=rng)
    pairs = torch.triu_indices(n, n, offset=1)
    complete = torch.zeros((n, n), dtype=torch.long)
    complete[graph.pairs[0], graph.pairs[1]] = graph.bonds
    complete[graph.pairs[1], graph.pairs[0]] = graph.bonds
    atoms = graph.atoms[order]
    bonds = complete[order[pairs[0]], order[pairs[1]]]
    if masks is None:
        atom_mask = torch.rand(n, generator=rng) < atom_rate
        if not atom_mask.any():
            atom_mask[torch.randint(n, (1,), generator=rng)] = True
        pair_mask = torch.rand(len(bonds), generator=rng) < bond_rate
        if len(bonds) and not pair_mask.any():
            pair_mask[torch.randint(len(bonds), (1,), generator=rng)] = True
    else:
        atom_mask, pair_mask = masks
    # Pair selection is independent of the original class, including the no-bond class.
    observed = (bonds > 0) & ~pair_mask
    edges, types = pairs[:, observed], bonds[observed]
    forest, forest_types, priority = structural_forest(n, edges, types)
    visible = Visible(atoms.masked_fill(atom_mask[:, None], 0), atom_mask, torch.arange(n),
                      edges, types, forest, forest_types, priority, pairs[:, pair_mask], (n,))
    return visible, Target(atoms[atom_mask], bonds[pair_mask], graph, order)


def batch_graphs(examples):
    visible, targets = zip(*examples)
    offsets = [0]
    for item in visible:
        offsets.append(offsets[-1] + item.sizes[0])
    parts = {}
    for field in fields(Visible):
        name = field.name
        values = [getattr(item, name) for item in visible]
        if name in {"edges", "forest", "queries"}:
            parts[name] = torch.cat([v + offset for v, offset in zip(values, offsets)], dim=1)
        elif name == "sizes":
            parts[name] = tuple(item.sizes[0] for item in visible)
        else:
            parts[name] = torch.cat(values)
    return Visible(**parts), targets
