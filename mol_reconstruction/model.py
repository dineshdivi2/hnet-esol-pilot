"""A graph encoder, connected grouping, and a masked reconstruction decoder."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .data import ATOM_CLASSES, BOND_TYPES, Components


METHODS = ("full", "structural", "adaptive")


class BondMessages(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.bond = nn.Embedding(len(BOND_TYPES), width)
        self.message = nn.Linear(width, width)
        self.output = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.LayerNorm(width))

    def forward(self, features, edges, types):
        left, right = edges
        source = torch.cat((left, right))
        destination = torch.cat((right, left))
        messages = F.gelu(self.message(features[source]) + self.bond(types.repeat(2)))
        pooled = torch.zeros_like(features).index_add_(0, destination, messages)
        degree = torch.bincount(destination, minlength=len(features)).clamp_min(1)
        return features + self.output(torch.cat((features, pooled / degree[:, None]), dim=1))


@dataclass
class Compressed:
    features: torch.Tensor
    assignment: torch.Tensor
    counts: tuple
    edges: torch.Tensor
    edge_types: torch.Tensor
    budget_loss: torch.Tensor


def connected_assignment(sizes, forest, selected, device):
    components = Components(sum(sizes))
    for left, right in forest[:, selected].detach().cpu().T.tolist():
        components.join(left, right)
    offset, counts, assignments = 0, [], []
    for count in sizes:
        group_offset = sum(counts)
        groups = {}
        for atom in range(offset, offset + count):
            group = groups.setdefault(components.root(atom), group_offset + len(groups))
            assignments.append(group)
        counts.append(len(groups))
        offset += count
    return torch.tensor(assignments, device=device), tuple(counts)


class Grouping(nn.Module):
    def __init__(self, width, method, keep):
        super().__init__()
        if method not in METHODS or not 0 < keep <= 1:
            raise ValueError("Invalid grouping method or average keep fraction.")
        self.method, self.keep = method, keep
        if method == "adaptive":
            self.bond = nn.Embedding(len(BOND_TYPES), width)
            self.router = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, features, view):
        budget_loss = features.new_zeros(())
        if self.method == "full":
            return Compressed(features, torch.arange(len(features), device=features.device), view.sizes,
                              view.edges, view.edge_types, budget_loss)

        candidates = view.forest.shape[1]
        merges = min(candidates, len(features) - math.ceil(self.keep * len(features)))
        scores = view.priority
        if self.method == "adaptive" and candidates:
            left, right = view.forest
            a, b = features[left], features[right]
            scores = self.router(torch.cat((a + b, (a - b).abs(), self.bond(view.forest_types)), 1)).squeeze(1)
            probabilities = scores.sigmoid()
            budget_loss = ((probabilities.sum() - merges) / len(features)).square()
            # The detached ranking defines hard connected groups. This zero-valued forward
            # term lets the reconstruction gradient depend on each proposed pair's score.
            gate = (probabilities - probabilities.detach())[:, None]
            features = features + torch.zeros_like(features).index_add_(0, left, gate * b).index_add_(0, right, gate * a)

        selected = scores.detach().argsort(descending=True, stable=True)[:merges]
        assignment, counts = connected_assignment(view.sizes, view.forest, selected, features.device)
        total = sum(counts)
        pooled = features.new_zeros((total, features.shape[1])).index_add_(0, assignment, features)
        pooled = pooled / torch.bincount(assignment, minlength=total)[:, None]
        edges = assignment[view.edges]
        between = edges[0] != edges[1]
        return Compressed(pooled, assignment, counts, edges[:, between], view.edge_types[between], budget_loss)


class MolecularEncoder(nn.Module):
    def __init__(self, width, max_atoms, method, keep):
        super().__init__()
        self.atom = nn.ModuleList(nn.Embedding(n, width) for n in ATOM_CLASSES)
        self.mask = nn.Parameter(torch.zeros(width))
        self.slots = nn.Embedding(max_atoms, width)
        self.local = nn.ModuleList(BondMessages(width) for _ in range(2))
        self.coarse = BondMessages(width)
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0, batch_first=True, norm_first=True)
        self.backbone = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.grouping = Grouping(width, method, keep)

    def forward(self, view):
        features = sum(embedding(view.atoms[:, i]) for i, embedding in enumerate(self.atom))
        features = torch.where(view.atom_mask[:, None], self.mask, features) + self.slots(view.slots)
        for layer in self.local:
            features = layer(features, view.edges, view.edge_types)
        compressed = self.grouping(features, view)
        coarse = self.coarse(compressed.features, compressed.edges, compressed.edge_types)
        padded = pad_sequence(coarse.split(compressed.counts), batch_first=True)
        keep = torch.arange(padded.shape[1], device=coarse.device)[None, :] < coarse.new_tensor(
            compressed.counts, dtype=torch.long
        )[:, None]
        compressed.features = self.backbone(padded, src_key_padding_mask=~keep)[keep]
        return compressed


class MaskedDecoder(nn.Module):
    def __init__(self, width, max_atoms):
        super().__init__()
        self.slots = nn.Embedding(max_atoms, width)
        self.expand = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.LayerNorm(width))
        self.atom_heads = nn.ModuleList(nn.Linear(width, n) for n in ATOM_CLASSES)
        self.bond_head = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, len(BOND_TYPES)))

    def forward(self, latents, slots, atom_mask, queries):
        nodes = self.expand(torch.cat((latents, self.slots(slots)), dim=1))
        left, right = nodes[queries[0]], nodes[queries[1]]
        atom_logits = [head(nodes[atom_mask]) for head in self.atom_heads]
        bond_logits = self.bond_head(torch.cat((left + right, (left - right).abs()), dim=1))
        return atom_logits, bond_logits


class MoleculeAutoencoder(nn.Module):
    def __init__(self, method, width=48, max_atoms=64, keep=0.6):
        super().__init__()
        # Keep common initialization aligned across the three variants.
        self.decoder = MaskedDecoder(width, max_atoms)
        self.encoder = MolecularEncoder(width, max_atoms, method, keep)

    def forward(self, view):
        compressed = self.encoder(view)
        slots = compressed.features[compressed.assignment]
        atoms, bonds = self.decoder(slots, view.slots, view.atom_mask, view.queries)
        return atoms, bonds, compressed


def reconstruction_loss(prediction, targets, budget_weight):
    atoms, bonds, compressed = prediction
    elements = torch.cat([target.atoms for target in targets]).to(bonds.device)
    bond_labels = torch.cat([target.bonds for target in targets]).to(bonds.device)
    atom_loss = sum(F.cross_entropy(logits, elements[:, i]) for i, logits in enumerate(atoms)) / len(atoms)
    bond_loss = bonds.new_zeros(())
    if len(bond_labels):
        loss = F.cross_entropy(bonds, bond_labels, reduction="none")
        positive = bond_labels > 0
        # Give masked positive bonds and absent bonds equal total weight when both are present.
        bond_loss = (loss[positive].mean() + loss[~positive].mean()) / 2 if positive.any() and (~positive).any() else loss.mean()
    return atom_loss + bond_loss + budget_weight * compressed.budget_loss
