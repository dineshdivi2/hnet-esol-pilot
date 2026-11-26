"""Prepare Phase 7 inputs on CPU and save a frozen, inspectable protocol."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

from .downstream import DATA_URL, assign_splits, scaffold_group
from .million_pretraining import FULL_SHA
from .structure_retrieval import queries_for

MODELS = ("learned", "fixed", "byte")
CHECKPOINT_RUN = "chembl36-million-01"
REGRESSION = {
    "esol": ("delaney-processed.csv", "smiles", "measured log solubility in mols per litre"),
    "freesolv": ("SAMPL.csv", "smiles", "expt"),
    "lipophilicity": ("Lipophilicity.csv", "smiles", "exp"),
}
CLASSIFICATION = {"bbbp", "clintox"}
GROUPS = {name: Chem.MolFromSmarts(pattern) for name, pattern in {
    "carbonyl": "[CX3]=[OX1]", "amide": "[NX3][CX3](=[OX1])",
    "carboxylic_acid": "[CX3](=[OX1])[OX2H1]", "hydroxyl": "[OX2H][#6]",
}.items()}
STRUCTURAL_BINARY = set(GROUPS) | {"charged"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def config_from(path):
    config = json.loads(Path(path).read_bytes())
    fractions = config["fractions"]
    if sorted(set(fractions)) != fractions or not 0 < fractions[0] <= fractions[-1] == 1:
        raise ValueError("Fractions must be unique, increasing, positive, and end at 1")
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Specify distinct probe seeds")
    if not config["datasets"] or set(config["datasets"]) - (REGRESSION.keys() | CLASSIFICATION):
        raise ValueError("Unknown or empty dataset selection")
    if len(set(config["datasets"])) != len(config["datasets"]):
        raise ValueError("Dataset selection contains duplicates")
    if not config["heads"] or set(config["heads"]) - {"linear", "mlp"} or "linear" not in config["heads"]:
        raise ValueError("Select the linear head, optionally with the secondary MLP")
    if not config["regularization"] or any(not math.isfinite(x) or x <= 0 for x in config["regularization"]):
        raise ValueError("Regularization strengths must be finite and positive")
    for name in ("minimum_class_count", "structural_molecules", "robustness_molecules_per_dataset", "randomizations"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config["checkpoint_run"] != CHECKPOINT_RUN:
        raise ValueError("Phase 7 uses the three original 1M checkpoints")
    return config


def label_order(rows, task, classification, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        if task in row["labels"]:
            groups[row["labels"][task] if classification else 0].append(index)
    ordered = []
    for label, members in sorted(groups.items()):
        rng.shuffle(members)
        ordered.extend(((rank + .5) / len(members), label, index) for rank, index in enumerate(members))
    return [index for _, _, index in sorted(ordered)]


def regression_rows(raw, spec, training, groups):
    filename, smiles_column, target = spec
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    if not {smiles_column, target} <= set(reader.fieldnames or []):
        raise ValueError(f"Missing columns in {filename}")
    stats, molecules = Counter(), {}
    with rdBase.BlockLogs():
        for row in reader:
            stats["source_rows"] += 1
            molecule = Chem.MolFromSmiles(row[smiles_column].strip())
            try:
                value = float(row[target])
            except (ValueError, TypeError):
                value = math.nan
            if molecule is None or not molecule.GetNumAtoms() or not math.isfinite(value):
                stats["invalid_rows"] += 1
                continue
            smiles = Chem.MolToSmiles(molecule, isomericSmiles=True)
            if "." in smiles or not smiles.isascii() or not 3 <= len(smiles) <= 256:
                stats["out_of_scope_rows"] += 1
                continue
            if smiles not in molecules:
                group = scaffold_group(molecule)
                molecules[smiles] = (group, set())
            else:
                stats["duplicate_rows"] += 1
            molecules[smiles][1].add(value)
    rows = []
    for smiles, (group, values) in sorted(molecules.items()):
        stats["exact_pretraining_overlap"] += smiles in training
        stats["pretraining_scaffold_overlap"] += group in groups
        if smiles in training:
            continue
        if len(values) != 1:
            stats["conflicting_labels"] += 1
            continue
        rows.append(dict(smiles=smiles, group=group, labels={},
                         target=next(iter(values)), pretraining_scaffold_seen=group in groups))
    splits = assign_splits(rows, ())
    for split_rows in splits.values():
        for row in split_rows:
            row["labels"]["property"] = row.pop("target")
    return dict(tasks=["property"], splits=splits, audit=dict(stats),
                kind="regression", target_column=target, source_sha256=digest(raw))


def structural_row(row):
    molecule = Chem.MolFromSmiles(row["smiles"])
    labels = dict(
        heavy_atoms=molecule.GetNumHeavyAtoms(), heteroatoms=Lipinski.NumHeteroatoms(molecule),
        aromatic_rings=rdMolDescriptors.CalcNumAromaticRings(molecule),
        formal_charge=Chem.GetFormalCharge(molecule), hbd=Lipinski.NumHDonors(molecule),
        hba=Lipinski.NumHAcceptors(molecule), rotatable_bonds=Lipinski.NumRotatableBonds(molecule),
        molecular_weight=Descriptors.MolWt(molecule),
        stereocenters=len(Chem.FindMolChiralCenters(molecule, includeUnassigned=True)),
        charged=int(Chem.GetFormalCharge(molecule) != 0),
    )
    labels.update({name: int(molecule.HasSubstructMatch(pattern)) for name, pattern in GROUPS.items()})
    return dict(smiles=row["smiles"], group=row["group"], labels=labels,
                pretraining_scaffold_seen=False)


def serialization_views(smiles, count, seed):
    molecule = Chem.MolFromSmiles(smiles)
    views = dict.fromkeys(Chem.MolToRandomSmilesVect(molecule, count * 32, randomSeed=seed,
                                                    isomericSmiles=True))
    output = [smiles]
    for alternate in views:
        if alternate == smiles or len(alternate.encode()) > 256:
            continue
        if Chem.MolToSmiles(Chem.MolFromSmiles(alternate), isomericSmiles=True) != smiles:
            raise ValueError("Random SMILES changed molecular identity")
        output.append(alternate)
        if len(output) == count + 1:
            return output
    return []


def prepare(config, full_path, classification_path, output, data_dir=None):
    raw = full_path.read_bytes()
    if digest(raw) != FULL_SHA:
        raise ValueError("Expected the frozen 1M pretraining manifest")
    uncompressed = gzip.decompress(raw)
    frozen = json.loads(uncompressed)["splits"]
    training = {row["smiles"] for row in frozen["train"]}
    groups = {row["group"] for row in frozen["train"]}
    if len(training) != 1_000_000:
        raise ValueError("Expected one million distinct pretraining molecules")
    classes = {}
    class_hash = None
    if CLASSIFICATION & set(config["datasets"]):
        class_raw = classification_path.read_bytes()
        class_hash = digest(class_raw)
        classes = json.loads(class_raw)
        if classes["chembl_manifest_sha256"] != digest(uncompressed):
            raise ValueError("Classification manifest was built against a different corpus")
        classes = classes["datasets"]
    datasets, variants = {}, {}
    for name in config["datasets"]:
        if name in CLASSIFICATION:
            benchmark = classes[name] | {"kind": "classification"}
        else:
            spec = REGRESSION[name]
            if data_dir is None:
                with urlopen(DATA_URL + spec[0], timeout=30) as response:
                    source = response.read()
            else:
                source = (data_dir / spec[0]).read_bytes()
            benchmark = regression_rows(source, spec, training, groups)
        seen_groups = set()
        audit = {}
        for split, rows in benchmark["splits"].items():
            split_groups = {row["group"] for row in rows}
            if seen_groups & split_groups:
                raise ValueError(f"{name}: overlapping downstream scaffold groups")
            seen_groups |= split_groups
            if any(row["smiles"] in training for row in rows):
                raise ValueError(f"{name}: exact pretraining leakage")
            for row in rows:
                row["pretraining_scaffold_seen"] = row["group"] in groups
            audit[split] = dict(rows=len(rows), scaffold_overlap=sum(
                row["pretraining_scaffold_seen"] for row in rows))
        orders = {task: {str(seed): label_order(benchmark["splits"]["train"], task,
                                               benchmark["kind"] == "classification", seed)
                         for seed in config["seeds"]} for task in benchmark["tasks"]}
        datasets[name] = benchmark | {"post_filter_audit": audit, "label_orders": orders}
        candidates = list(benchmark["splits"]["test"])
        random.Random(config["projection_seed"]).shuffle(candidates)
        variants[name] = {}
        for index, row in enumerate(candidates):
            views = serialization_views(row["smiles"], config["randomizations"], index + 1)
            if views:
                variants[name][row["smiles"]] = views
            if len(variants[name]) == config["robustness_molecules_per_dataset"]:
                break
    held_out = [row for row in frozen["test"] if row["group"] not in groups]
    if len(held_out) != len(frozen["test"]):
        raise ValueError("ChEMBL test contains pretraining scaffold overlap")
    sample = random.Random(config["projection_seed"]).sample(
        held_out, min(len(held_out), config["structural_molecules"]))
    structure = assign_splits([structural_row(row) for row in sample], ())
    hard = queries_for([row["smiles"] for row in held_out])
    texts = {row["smiles"] for benchmark in datasets.values()
             for rows in benchmark["splits"].values() for row in rows}
    texts.update(row["smiles"] for rows in structure.values() for row in rows)
    texts.update(text for dataset in variants.values() for views in dataset.values() for text in views)
    texts.update(text for query in hard for text in (query["canonical"], query["alternate"], *query["negatives"]))
    save_json(output, dict(schema=1, config=config, corpus_sha256=FULL_SHA, classification_sha256=class_hash,
                           rdkit=rdBase.rdkitVersion, datasets=datasets, structure=structure,
                           robustness=variants, hard_queries=hard, texts=sorted(texts)))
    print(f"Prepared {len(texts):,} serializations and {len(hard)} existing-benchmark hard queries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--classification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    prepare(config_from(args.config), args.full, args.classification, args.output, args.data_dir)


if __name__ == "__main__":
    main()
