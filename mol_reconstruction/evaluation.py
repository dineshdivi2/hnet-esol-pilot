"""Masked-position metrics, RDKit graph checks, and qualitative drawings."""

from collections import Counter
from itertools import islice

import torch
from PIL import ImageDraw
from rdkit import Chem, rdBase
from rdkit.Chem import Draw

from .data import BOND_TYPES, Components
from .model import reconstruction_loss


def assemble(view, atom_predictions, bond_predictions):
    """Assemble visible inputs and predictions without access to any targets."""
    values = view.atoms.clone()
    values[view.atom_mask] = atom_predictions
    molecule = Chem.RWMol()
    for element, charge, aromatic, hydrogens, no_implicit in values.tolist():
        atom = Chem.Atom(element + 1)
        atom.SetFormalCharge(charge - 5)
        atom.SetIsAromatic(bool(aromatic))
        atom.SetNumExplicitHs(hydrogens)
        atom.SetNoImplicit(bool(no_implicit))
        molecule.AddAtom(atom)
    for pairs, labels in ((view.edges, view.edge_types), (view.queries, bond_predictions)):
        for (left, right), kind in zip(pairs.T.tolist(), labels.tolist()):
            if kind:
                molecule.AddBond(left, right, BOND_TYPES[kind])
    with rdBase.BlockLogs():
        if Chem.SanitizeMol(molecule, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
            return None
    return molecule


def group_checks(view, assignment, target, totals):
    components = Components(len(assignment))
    for left, right in view.edges.T.tolist():
        if assignment[left] == assignment[right]:
            components.join(left, right)
    roots = {}
    for atom, group in enumerate(assignment):
        roots.setdefault(group, set()).add(components.root(atom))
    totals["groups"] += len(roots)
    totals["connected_groups"] += sum(len(root_set) == 1 for root_set in roots.values())
    original_group = {original: assignment[i] for i, original in enumerate(target.order.tolist())}
    regions = target.graph.groups.get("conjugated", ())
    totals["regions"] += len(regions)
    totals["kept_regions"] += sum(len({original_group[atom] for atom in region}) == 1 for region in regions)


def predict_bonds(bond_logits, threshold=None):
    if threshold is None:
        return bond_logits.argmax(1).cpu()
    probability = 1 - bond_logits.softmax(1)[:, 0]
    kind = bond_logits[:, 1:].argmax(1) + 1
    return kind.masked_fill(probability < threshold, 0).cpu()


def predict_labels(atom_logits, bond_logits, threshold=None):
    return torch.stack([head.argmax(1) for head in atom_logits], dim=1).cpu(), predict_bonds(bond_logits, threshold)


@torch.no_grad()
def calibrate_bonds(model, batches, device):
    """Select on validation typed-bond F1; the test split is outside this call."""
    model.eval()
    candidates = (None, 0.6, 0.7, 0.8, 0.9, 0.95)
    totals = {threshold: Counter() for threshold in candidates}
    for view, targets, _ in batches:
        _, logits, _ = model(view.to(device))
        truth = torch.cat([target.bonds for target in targets])
        for threshold, counts in totals.items():
            actual = predict_bonds(logits, threshold)
            counts["correct"] += int(((actual == truth) & (truth > 0)).sum())
            counts["positive"] += int((truth > 0).sum()) + int((actual > 0).sum())
    return max(candidates, key=lambda threshold: 2 * totals[threshold]["correct"]
               / max(1, totals[threshold]["positive"]))


@torch.no_grad()
def evaluate(model, batches, device, graph_metrics=False, bond_threshold=None):
    model.eval()
    totals = Counter()
    losses, positions, group_sizes = [], [], []
    for view, targets, examples in batches:
        prediction = model(view.to(device))
        losses.append((float(reconstruction_loss(prediction, targets, 0)), len(targets)))
        atoms, bonds = predict_labels(*prediction[:2], threshold=bond_threshold)
        compressed = prediction[2]
        positions.extend(compressed.counts)
        group_sizes.extend(torch.bincount(compressed.assignment).cpu().tolist())
        expected_atoms = torch.cat([t.atoms for t in targets])
        expected_bonds = torch.cat([t.bonds for t in targets])
        totals["masked_atoms"] += len(atoms)
        totals["elements_correct"] += int((atoms[:, 0] == expected_atoms[:, 0]).sum())
        totals["atoms_correct"] += int((atoms == expected_atoms).all(1).sum())
        totals["masked_pairs"] += len(bonds)
        totals["bonds_correct"] += int((bonds == expected_bonds).sum())
        totals["positive_pairs"] += int((expected_bonds > 0).sum())
        totals["positive_correct"] += int(((bonds == expected_bonds) & (expected_bonds > 0)).sum())
        totals["predicted_positive"] += int((bonds > 0).sum())
        if graph_metrics:
            atom_start = bond_start = node_start = 0
            for item, target in examples:
                atom_end, bond_end = atom_start + len(target.atoms), bond_start + len(target.bonds)
                node_end = node_start + item.sizes[0]
                reconstruction = assemble(item, atoms[atom_start:atom_end], bonds[bond_start:bond_end])
                totals["molecules"] += 1
                if reconstruction is not None:
                    totals["valid"] += 1
                    canonical = Chem.MolToSmiles(reconstruction, isomericSmiles=False)
                    original = Chem.MolToSmiles(Chem.MolFromSmiles(target.graph.smiles), isomericSmiles=False)
                    totals["exact"] += canonical == original
                group_checks(item, compressed.assignment[node_start:node_end].cpu().tolist(), target, totals)
                atom_start, bond_start, node_start = atom_end, bond_end, node_end

    def rate(numerator, denominator):
        return totals[numerator] / totals[denominator] if totals[denominator] else None

    metrics = {
        "loss": sum(loss * count for loss, count in losses) / sum(count for _, count in losses),
        "atom_element_accuracy": rate("elements_correct", "masked_atoms"),
        "atom_feature_accuracy": rate("atoms_correct", "masked_atoms"),
        "bond_accuracy": rate("bonds_correct", "masked_pairs"),
        "positive_bond_precision": rate("positive_correct", "predicted_positive"),
        "positive_bond_recall": rate("positive_correct", "positive_pairs"),
        "mean_positions": sum(positions) / len(positions),
        "position_histogram": dict(sorted(Counter(positions).items())),
        "group_size_histogram": dict(sorted(Counter(group_sizes).items())),
        "compression_ratio_atoms_per_position": sum(group_sizes) / sum(positions),
    }
    if graph_metrics:
        metrics.update(validity=rate("valid", "molecules"),
                       exact_constitution=rate("exact", "molecules"),
                       connected_group_rate=rate("connected_groups", "groups"),
                       conjugated_group_coverage=rate("kept_regions", "regions"), counts=dict(totals))
    return metrics


@torch.no_grad()
def decoded_examples(model, batches, device, bond_threshold):
    for visible, _, examples in batches:
        prediction = model(visible.to(device))
        atoms, bonds = predict_labels(*prediction[:2], threshold=bond_threshold)
        assignments = prediction[2].assignment.cpu().tolist()
        atom_start = bond_start = node_start = 0
        for view, target in examples:
            atom_end, bond_end = atom_start + len(target.atoms), bond_start + len(target.bonds)
            node_end = node_start + view.sizes[0]
            reconstruction = assemble(view, atoms[atom_start:atom_end], bonds[bond_start:bond_end])
            yield target, assignments[node_start:node_end], reconstruction
            atom_start, bond_start, node_start = atom_end, bond_end, node_end


@torch.no_grad()
def draw_examples(model, batches, device, path, count=3, bond_threshold=None):
    model.eval()
    results = decoded_examples(model, batches, device, bond_threshold)
    chosen = list(islice(results, count))
    if not any(result[2] is not None for result in chosen):
        first_valid = next((result for result in results if result[2] is not None), None)
        if first_valid is not None:
            chosen.append(first_valid)
    palette = ((0.64, 0.79, 0.96), (0.99, 0.72, 0.50), (0.66, 0.83, 0.67),
               (0.87, 0.75, 0.93), (0.96, 0.86, 0.56), (0.63, 0.86, 0.85))
    molecules, highlights, colors, captions = [], [], [], []
    for i, (target, assignment, reconstructed) in enumerate(chosen):
        graph = Chem.RenumberAtoms(Chem.MolFromSmiles(target.graph.smiles), target.order.tolist())
        group_ids = {group: i for i, group in enumerate(dict.fromkeys(assignment))}
        molecules.extend((graph, graph, reconstructed if reconstructed is not None else Chem.Mol()))
        highlights.extend(([], list(range(len(assignment))), []))
        colors.extend(({}, {i: palette[group_ids[group] % len(palette)] for i, group in enumerate(assignment)}, {}))
        captions.extend(("Original" if i < count else "Original (first valid case)", f"Encoded groups: {len(group_ids)}",
                         "Masked completion" if reconstructed is not None else "Invalid completion"))
    image = Draw.MolsToGridImage(molecules, molsPerRow=3, subImgSize=(300, 210), legends=captions,
                                 highlightAtomLists=highlights, highlightAtomColors=colors, useSVG=False)
    drawer = ImageDraw.Draw(image)
    for i, (_, _, reconstructed) in enumerate(chosen):
        if reconstructed is None:
            drawer.text((750, i * 210 + 190), "Invalid completion", fill="black", anchor="mm")
    image.save(path)
