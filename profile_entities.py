"""Measure graph-defined entity sizes and byte-chunk coverage on MoleculeNet data."""

import argparse
import ast
import csv
import hashlib
import io
import re
from pathlib import Path
from statistics import median, quantiles
from urllib.request import urlopen

import selfies
from rdkit import Chem, rdBase
from rdkit.Chem import BRICS


DATASETS = {
    "ESOL": "delaney-processed.csv",
    "FreeSolv": "SAMPL.csv",
    "Lipophilicity": "Lipophilicity.csv",
}
DATA_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/"
# Atom lexemes only. Each corresponds to one atom in RDKit's SMILES output order.
ATOM = re.compile(r"\[[^\]]+\]|Br|Cl|[BCNOPSFIbcnops*]")
WIDTHS = (4, 9, 16)


def molecules(raw):
    """Use the benchmark's canonical identities and paired-format eligibility."""
    canonical = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        molecule = Chem.MolFromSmiles(row["smiles"])
        if molecule is None:
            raise ValueError("Dataset contains invalid SMILES.")
        canonical[Chem.MolToSmiles(molecule)] = molecule
    for smiles, molecule in sorted(canonical.items()):
        try:
            encoded = selfies.encoder(smiles)
        except selfies.EncoderError:
            continue
        if encoded:
            yield smiles, encoded, molecule


def graph_components(molecule, removed_bond_ids):
    graph = Chem.FragmentOnBonds(molecule, removed_bond_ids, addDummies=False) if removed_bond_ids else molecule
    return Chem.GetMolFrags(graph, sanitizeFrags=False)


def group_definitions(molecule):
    cuts = [molecule.GetBondBetweenAtoms(*pair) for pair, _ in BRICS.FindBRICSBonds(molecule)]
    brics = graph_components(molecule, [bond.GetIdx() for bond in cuts])
    conjugation_preserving = graph_components(
        molecule, [bond.GetIdx() for bond in cuts if not bond.GetIsConjugated()]
    )
    conjugated = graph_components(
        molecule, [bond.GetIdx() for bond in molecule.GetBonds() if not bond.GetIsConjugated()]
    )
    return brics, conjugation_preserving, [group for group in conjugated if len(group) > 1]


def atom_byte_locations(smiles, molecule):
    # MolToSmiles records original atom IDs in traversal order. MoleculeNet SMILES is ASCII.
    order = ast.literal_eval(molecule.GetProp("_smilesAtomOutputOrder"))
    spans = [(match.start(), match.end() - 1) for match in ATOM.finditer(smiles)]
    if not smiles.isascii() or len(spans) != len(order) or len(order) != molecule.GetNumAtoms():
        raise ValueError(f"Cannot align the SMILES atom lexemes for {smiles!r}.")
    return {atom: (rank, start, end) for rank, (atom, (start, end)) in enumerate(zip(order, spans))}


def graph_group_stats(groups, molecule, locations):
    for group in groups:
        ranks = [locations[atom][0] for atom in group]
        start = min(locations[atom][1] for atom in group)
        end = max(locations[atom][2] for atom in group)
        serialized = Chem.MolFragmentToSmiles(molecule, atomsToUse=list(group))
        yield (len(group), len(serialized.encode()), max(ranks) - min(ranks) + 1 == len(ranks), start, end)


def distribution(values):
    p90 = quantiles(values, n=10, method="inclusive")[-1]
    return f"{median(values):g} / {p90:g}"


def profile(name, raw):
    totals = {"SMILES bytes": [], "SELFIES bytes": [], "SELFIES symbols": [], "BRICS fragments": [],
              "Conjugation-preserving fragments": []}
    groups = {"BRICS": [], "Conjugation-preserving": [], "Conjugated": []}
    split_groups = 0
    molecule_count = 0
    for smiles, encoded, molecule in molecules(raw):
        molecule_count += 1
        # Save traversal before MolFragmentToSmiles changes per-molecule output metadata.
        locations = atom_byte_locations(smiles, molecule)
        brics, protected, conjugated = group_definitions(molecule)
        memberships = {atom: part for part, group in enumerate(brics) for atom in group}
        protected_memberships = {atom: part for part, group in enumerate(protected) for atom in group}
        split_groups += sum(len({memberships[atom] for atom in group}) > 1 for group in conjugated)
        assert all(len({protected_memberships[atom] for atom in group}) == 1 for group in conjugated)
        for label, values in zip(totals, (len(smiles), len(encoded.encode()),
                                         selfies.len_selfies(encoded), len(brics), len(protected))):
            totals[label].append(values)
        for label, partition in zip(groups, (brics, protected, conjugated)):
            groups[label].extend(graph_group_stats(partition, molecule, locations))

    print(f"\n{name}\t{molecule_count} molecules\tsha256 {hashlib.sha256(raw).hexdigest()}")
    for label, values in totals.items():
        print(f"{label}\tp50 / p90: {distribution(values)}")
    for label, values in groups.items():
        atom_counts, sizes, contiguous, starts, ends = zip(*values)
        print(f"{label}\tn={len(values)}\tatoms p50 / p90: {distribution(atom_counts)}"
              f"\tfragment-rendering bytes p50 / p90: {distribution(sizes)}"
              f"\toriginal SMILES span bytes p50 / p90: {distribution([b - a + 1 for a, b in zip(starts, ends)])}"
              f"\tatom-order contiguous: {sum(contiguous) / len(values):.1%}")
        if label == "Conjugated":
            fits = [sum(b - a + 1 <= width for a, b in zip(starts, ends)) / len(values) for width in WIDTHS]
            coverage = [sum(a // width == b // width for a, b in zip(starts, ends)) / len(values)
                        for width in WIDTHS]
            print("Conjugated group spans short enough to fit: "
                  + ", ".join(f"{width} bytes {fraction:.1%}" for width, fraction in zip(WIDTHS, fits)))
            print("Conjugated groups wholly within one fixed chunk: "
                  + ", ".join(f"{width} bytes {fraction:.1%}" for width, fraction in zip(WIDTHS, coverage)))
            print(f"Conjugated groups split by standard BRICS: {split_groups}/{len(values)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Read the three existing MoleculeNet CSVs from this folder.")
    args = parser.parse_args()
    print(f"RDKit {rdBase.rdkitVersion}, SELFIES {selfies.__version__}")
    for name, filename in DATASETS.items():
        if args.data_dir:
            raw = (args.data_dir / filename).read_bytes()
        else:
            with urlopen(DATA_URL + filename, timeout=30) as response:
                raw = response.read()
        profile(name, raw)


if __name__ == "__main__":
    main()
