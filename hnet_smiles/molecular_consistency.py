"""Auxiliary supervision for original byte-native H-Net routing."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from itertools import accumulate
import json
import random

import torch
from rdkit import Chem
from torch.nn import functional as F

from .boundary_audit import lex
from .corpus import packed
from .train import ratio_penalty


MODES = ("original", "contrastive", "membership", "connectivity")
RATIOS = (2, 3)


@dataclass(frozen=True, slots=True)
class View:
    smiles: str
    # Half-open byte spans, keyed by the original RDKit atom index.
    spans: tuple


@dataclass(frozen=True, slots=True)
class MolecularRecord:
    views: tuple
    adjacency: tuple
    pairs: tuple
    graph_near_pairs: int
    feasible_graph_pairs: int


def atom_subset(spans, start, stop):
    return sum(1 << i for i, (left, right) in enumerate(spans) if start <= left and right <= stop)


def connected(atoms, adjacency):
    if not atoms:
        return False
    pending = atoms & -atoms
    remaining = atoms ^ pending
    while pending:
        entry = pending & -pending
        neighbors = adjacency[entry.bit_length() - 1] & remaining
        pending = (pending ^ entry) | neighbors
        remaining ^= neighbors
    return remaining == 0


def make_view(molecule, original_indices, expected_identity, *, canonical=False):
    text = Chem.MolToSmiles(molecule, canonical=canonical, isomericSmiles=True)
    order = json.loads(molecule.GetProp("_smilesAtomOutputOrder"))
    spans = [(start, stop) for start, stop, kind in lex(text) if kind == "atom"]
    reparsed = Chem.MolFromSmiles(text)
    if (reparsed is None or Chem.MolToSmiles(reparsed, isomericSmiles=True) != expected_identity
            or len(order) != len(spans) or sorted(order) != list(range(len(original_indices)))):
        raise ValueError("Cannot verify atom correspondence across SMILES views")
    mapped = [None] * len(spans)
    output_to_original = [original_indices[index] for index in order]
    for atom, span in zip(output_to_original, spans, strict=True):
        mapped[atom] = span
    return View(text, tuple(mapped))


def set_bits(atoms):
    while atoms:
        entry = atoms & -atoms
        yield entry.bit_length() - 1
        atoms ^= entry


def graph_near_pairs(adjacency):
    for atom, neighbors in enumerate(adjacency):
        nearby = neighbors
        for neighbor in set_bits(neighbors):
            nearby |= adjacency[neighbor]
        for partner in set_bits(nearby >> (atom + 1)):
            yield atom, partner + atom + 1


def make_record(smiles, rng, *, max_pair_width=32, max_pairs=48):
    """Create a deterministic traversed view and a permuted view of one graph."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Cannot align invalid SMILES: {smiles}")
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    atom_indices = list(range(molecule.GetNumAtoms()))
    identity = Chem.MolToSmiles(molecule, isomericSmiles=True)
    reference = make_view(molecule, atom_indices, identity, canonical=True)
    alternate = reference
    for _ in range(8):
        permutation = rng.sample(atom_indices, len(atom_indices))
        alternate = make_view(Chem.RenumberAtoms(molecule, permutation), permutation, identity)
        if alternate.smiles != reference.smiles and len(alternate.smiles) <= 256:
            break
    if alternate.smiles == reference.smiles or len(alternate.smiles) > 256:
        return None
    adjacency = tuple(sum(1 << n.GetIdx() for n in atom.GetNeighbors()) for atom in molecule.GetAtoms())
    pairs = []
    considered = 0
    for first, second in graph_near_pairs(adjacency):
        considered += 1
        intervals = [(min(view.spans[first][0], view.spans[second][0]),
                      max(view.spans[first][1], view.spans[second][1])) for view in (reference, alternate)]
        if all(stop - start <= max_pair_width and connected(atom_subset(view.spans, start, stop), adjacency)
               for view, (start, stop) in zip((reference, alternate), intervals, strict=True)):
            pairs.append(tuple(intervals))
    feasible = len(pairs)
    if feasible > max_pairs:
        pairs = rng.sample(pairs, max_pairs)
    return MolecularRecord((reference, alternate), adjacency, tuple(pairs), considered, feasible)


def build_records(smiles, *, seed=17):
    rng = random.Random(seed)
    records = []
    for text in smiles:
        record = make_record(text, rng)
        if record is not None:
            records.append(record)
    return records


def boundary_probabilities(routes):
    """Map nested routing back to packed BOS/byte positions at both levels."""
    if len(routes) != 2:
        raise ValueError("Hierarchy supervision requires two learned routing stages")
    first, second = routes
    first_prob = first.boundary_prob[..., 1].float()
    first_sites = first.boundary_mask.nonzero(as_tuple=True)[0]
    second_prob = torch.zeros_like(first_prob).scatter(0, first_sites, second.boundary_prob[..., 1].float())
    return (first_prob, second_prob), (first_sites, first_sites[second.boundary_mask])


def log_survival(probabilities):
    # The BOS has forced boundary probability 1. Clamping keeps all prefixes finite.
    return F.pad(torch.log1p(-probabilities.clamp(max=1 - 1e-6)).cumsum(0), (1, 0))


def span_indices(offsets, intervals, device):
    # Byte b appears at offset + 1 + b. A boundary at the first byte is allowed.
    left = torch.tensor([o + 2 + a for o, (a, _) in zip(offsets, intervals, strict=True)], device=device)
    right = torch.tensor([o + 1 + b for o, (_, b) in zip(offsets, intervals, strict=True)], device=device)
    return left, right


def retention_guard(masses, widths, cut_target):
    """Keep mean co-membership away from either constant collapse."""
    neutral = ((1 - cut_target) ** widths.float()).mean()
    average = masses.mean()
    lower, upper = 0.5 * neutral, 0.5 * (1 + neutral)
    return F.relu(lower - average).square() + F.relu(average - upper).square()


def co_membership(level, starts, metadata, device, cut_target):
    left_offsets, right_offsets, left_spans, right_spans = [], [], [], []
    for molecule, (left_offset, right_offset) in metadata:
        for left, right in molecule.pairs:
            left_offsets.append(left_offset)
            right_offsets.append(right_offset)
            left_spans.append(left)
            right_spans.append(right)
    if not left_spans:
        zero = level.sum() * 0
        return zero, zero, 0, 0
    prefix = log_survival(level)
    a, b = span_indices(left_offsets, left_spans, device)
    c, d = span_indices(right_offsets, right_spans, device)
    left = (prefix[b] - prefix[a]).exp()
    right = (prefix[d] - prefix[c]).exp()
    hard_prefix = F.pad(torch.zeros_like(level, dtype=torch.long).scatter(0, starts, 1).cumsum(0), (1, 0))
    same = ((hard_prefix[b] == hard_prefix[a]) == (hard_prefix[d] == hard_prefix[c])).sum()
    guard = (retention_guard(left, b - a, cut_target) + retention_guard(right, d - c, cut_target)) / 2
    return F.mse_loss(left, right), guard, len(left_spans), same


def chunk_summary(view, adjacency, starts, *, diagnose=True):
    """Return exact nonempty raw-byte intervals and graph-coherence counters."""
    # Starts are molecule-local positions including BOS. Drop any BOS-only span.
    cuts = [0, *(start - 1 for start in starts if start > 1), len(view.smiles)]
    intervals = list(zip(cuts, cuts[1:]))
    disconnected = []
    counts = Counter(chunks=len(intervals), atoms=len(view.spans))
    masks = [0] * len(intervals)
    for index, (start, stop) in enumerate(view.spans):
        chunk = bisect_right(cuts, start) - 1
        if stop <= cuts[chunk + 1]:
            masks[chunk] |= 1 << index
        else:
            counts["split_atoms"] += 1
    for (start, stop), atoms in zip(intervals, masks, strict=True):
        is_connected = connected(atoms, adjacency)
        if not atoms:
            counts["atomless_chunks"] += 1
        elif is_connected:
            counts["connected_chunks"] += 1
        else:
            counts["disconnected_chunks"] += 1
            disconnected.append((start, stop))
        if diagnose:
            count = atoms.bit_count()
            bucket = str(count) if count <= 2 else ("3_4" if count <= 4 else "5_plus")
            counts[f"chunks_atoms_{bucket}"] += 1
            counts[f"connected_chunks_atoms_{bucket}"] += is_connected
    if not diagnose:
        return intervals, disconnected, counts
    for j, neighbors in enumerate(adjacency):
        for i in set_bits(neighbors & ((1 << j) - 1)):
            counts["bonds"] += 1
            start = min(view.spans[i][0], view.spans[j][0])
            end = max(view.spans[i][1], view.spans[j][1])
            counts["bonds_inside_chunk"] += bisect_right(cuts, start) == bisect_right(cuts, end - 1)
    return intervals, disconnected, counts


def completed_readouts(decoded, molecule_count, position_chunks, device):
    # Raw interval ending at byte index b (exclusive) completes at packed
    # position offset+b. This is a real causal state of the byte decoder.
    ends = torch.tensor([offset + stop for offset, _, stop in position_chunks], device=device)
    values = decoded[ends].float()
    molecules = torch.tensor([molecule for _, molecule, _ in position_chunks], device=device)
    pooled = decoded.new_zeros((molecule_count, values.shape[-1]), dtype=torch.float32)
    counts = torch.bincount(molecules, minlength=molecule_count).unsqueeze(-1)
    return pooled.index_add_(0, molecules, values) / counts.clamp_min(1)


def hierarchy_stats(level, starts, decoded, views, records, offsets, device, *, cut_target=None, diagnose=True):
    counts = Counter()
    candidate_rows = []
    atom_offsets, atom_spans = [], []
    adjacent_offsets, adjacent_spans = [], []
    completed = []
    rng = random.Random(17)
    starts = starts.detach().cpu().tolist()
    for index, (view, record, offset, stop) in enumerate(zip(views, records, offsets[:-1], offsets[1:], strict=True)):
        local_sites = [position - offset for position in starts[bisect_right(starts, offset - 1):
                                                                 bisect_right(starts, stop - 1)]]
        intervals, disconnected, local_counts = chunk_summary(view, record.adjacency, local_sites, diagnose=diagnose)
        counts.update(local_counts)
        if decoded is not None:
            completed.extend((offset, index, end) for _, end in intervals)
        if diagnose:
            widths = [end - start for start, end in intervals]
            rng.shuffle(widths)
            control_sites = [0]
            cursor = 1
            for width in widths[:-1]:
                cursor += width
                control_sites.append(cursor)
            _, _, control = chunk_summary(view, record.adjacency, control_sites)
            counts.update({f"matched_{key}": val for key, val in control.items()})
        for atom in view.spans:
            if atom[1] - atom[0] > 1:
                atom_offsets.append(offset)
                atom_spans.append(atom)
        if cut_target is not None:
            # A size guard for C independent of cross-view atom agreement.
            # The shortlisted spans use successive complete atom lexemes only.
            ordered = sorted(view.spans)
            adjacent_offsets.extend([offset] * (len(ordered) - 1))
            adjacent_spans.extend((start, end) for (start, _), (_, end) in zip(ordered, ordered[1:]))
        # An interval starting at raw byte 0 includes the mandatory BOS start.
        candidate_rows.extend((offset + (start + 1 if start else 0), offset + start + 2,
                               offset + end + 1, stop) for start, end in disconnected)
    prefix = log_survival(level)
    disconnected_mass = level.sum() * 0
    atom_split_mass = level.sum() * 0
    if candidate_rows:
        start, inner, end, record_end = torch.tensor(candidate_rows, device=device).T
        closing = torch.where(end < record_end, level[end.clamp(max=len(level) - 1)], 1.0)
        mass = level[start] * (prefix[end] - prefix[inner]).exp() * closing
        disconnected_mass = mass.sum() / counts["chunks"]
    if atom_spans:
        left, right = span_indices(atom_offsets, atom_spans, device)
        atom_split_mass = (1 - (prefix[right] - prefix[left]).exp()).mean()
    coherence = (disconnected_mass + atom_split_mass) / 2
    singleton_guard = level.sum() * 0
    if adjacent_spans:
        left, right = span_indices(adjacent_offsets, adjacent_spans, device)
        singleton_guard = retention_guard((prefix[right] - prefix[left]).exp(), right - left, cut_target)
    stats = dict(counts, multibyte_atoms=len(atom_spans), disconnected_span_mass=disconnected_mass.detach(),
                 split_atom_mass=atom_split_mass.detach(), singleton_guard=singleton_guard.detach())
    readout = completed_readouts(decoded, len(views), completed, device) if decoded is not None else None
    return coherence + singleton_guard, readout, stats


def contrastive_loss(readouts, temperature):
    if len(readouts) < 4 or len(readouts) % 2 or temperature <= 0:
        raise ValueError("Contrastive learning needs at least two paired molecules and positive temperature")
    features = F.normalize(readouts.float(), dim=-1)
    first, second = features[::2], features[1::2]
    scores = first @ second.T / temperature
    labels = torch.arange(len(first), device=readouts.device)
    return (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2


@torch.no_grad()
def sequence_readouts(model, smiles, device):
    """Pool sequence-only causal states without atom correspondences or a graph."""
    ids, _, ends, longest = packed(smiles, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
        decoded, routes = model.backbone(model.embeddings(ids), cu_seqlens=ends, max_seqlen=longest)
    result = {"final_byte": decoded[ends[1:].long() - 1].float()}
    if routes:
        _, stages = boundary_probabilities(routes)
        offsets = ends.detach().cpu().tolist()
        for stage, sites in enumerate(stages, 1):
            sites = sites.detach().cpu().tolist()
            completed = []
            for row, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
                end_sites = [position - start - 1 for position in sites[bisect_right(sites, start + 1):
                                                                         bisect_right(sites, stop - 1)]]
                completed.extend((start, row, end) for end in [*end_sites, stop - start - 1])
            result[f"stage_{stage}_completed"] = completed_readouts(decoded, len(smiles), completed, ids.device)
    return result


def objective_terms(model, records, device, *, mode, diagnose=False, temperature=.1):
    """Return independent differentiable losses from one packed forward."""
    if mode not in MODES or not records:
        raise ValueError("Choose an objective and pass a nonempty molecular batch")
    paired = [molecule for molecule in records for _ in molecule.views]
    views = [view for molecule in records for view in molecule.views]
    ids, targets, ends, longest = packed([view.smiles for view in views], device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
        decoded, routes = model.backbone(model.embeddings(ids), cu_seqlens=ends, max_seqlen=longest)
        logits = model.lm_head(decoded)
    next_byte = F.cross_entropy(logits.float(), targets, reduction="none")
    original = next_byte.mean() + (.03 * ratio_penalty(routes, RATIOS) if routes else 0)
    metrics = {"prediction_nats": (next_byte.detach() * (targets < 256)).sum(),
               "bytes": ids.numel() - len(views), "packed_positions": ids.numel()}
    auxiliary = original.new_zeros(())
    if mode == "contrastive":
        auxiliary = contrastive_loss(decoded[ends[1:].long() - 1], temperature)
        metrics["contrastive"] = auxiliary.detach()

    if diagnose or mode in ("membership", "connectivity"):
        levels, starts_by_level = boundary_probabilities(routes)
        offsets = list(accumulate((len(view.smiles) + 1 for view in views), initial=0))
        metadata = list(zip(records, zip(offsets[:-1:2], offsets[1::2], strict=True), strict=True))
        parent_positions = ids.numel()
        for stage, (level, starts, ratio) in enumerate(zip(levels, starts_by_level, RATIOS, strict=True), 1):
            cut_target = 1. / (ratio if stage == 1 else ratio * RATIOS[0])
            stats = metrics[f"stage_{stage}"] = dict(input_positions=parent_positions, output_positions=len(starts))
            parent_positions = len(starts)
            if diagnose or mode == "membership":
                agreement, guard, pair_count, same = co_membership(level, starts, metadata, ids.device, cut_target)
                stats.update(eligible_atom_pairs=pair_count, graph_near_pairs=sum(r.graph_near_pairs for r in records),
                             feasible_graph_pairs=sum(r.feasible_graph_pairs for r in records), hard_pair_agreement=same,
                             consistency=agreement.detach(), membership_guard=guard.detach())
                if mode == "membership":
                    auxiliary = auxiliary + (agreement + guard) / len(RATIOS)
            if diagnose or mode == "connectivity":
                coherence, _, counts = hierarchy_stats(level, starts, None, views, paired, offsets, ids.device,
                                                        cut_target=cut_target, diagnose=diagnose)
                stats.update(counts, coherence=coherence.detach())
                if mode == "connectivity":
                    auxiliary = auxiliary + coherence / len(RATIOS)
    metrics["auxiliary"] = auxiliary.detach()
    return original, auxiliary, metrics


def auxiliary_forward(model, records, device, *, mode, weight=.05, diagnose=False, temperature=.1):
    original, auxiliary, metrics = objective_terms(model, records, device, mode=mode, diagnose=diagnose,
                                                    temperature=temperature)
    return original + weight * auxiliary, metrics
