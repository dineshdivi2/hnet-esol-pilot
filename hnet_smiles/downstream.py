"""Evaluate causal SMILES checkpoints on molecular properties and serialization consistency."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import random
import time
from collections import Counter, defaultdict
from functools import partial
from itertools import groupby
from pathlib import Path
from urllib.request import urlopen

import torch
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch.nn import functional as F

from mol_reconstruction.data import write_json
from .corpus import SPLITS, batches, packed
from .train import DEVICE, create_model, fix_boundary_selection, routing_modules

DATA_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/"
SOURCES = {
    "bbbp": ("BBBP.csv", ("p_np",)),
    "clintox": ("clintox.csv.gz", ("FDA_APPROVED", "CT_TOX")),
}
SEED = 17
SPLIT_WEIGHTS = (0.75, 0.125, 0.125)
ENCODE_BATCH = 32
PROBE_STEPS = 128
TUNE_STEPS = 96
REPRESENTATION_COUNT = 256
CHECKPOINTS = tuple(f"{model}-{select}" for model in ("learned", "fixed", "uncompressed")
                    for select in ("a", "best"))


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def scaffold_group(molecule):
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule)
    if scaffold:
        return "scaffold:" + scaffold
    return "acyclic:" + Chem.MolToSmiles(molecule, isomericSmiles=False)


def parse_properties(raw, filename, tasks, pretraining_smiles):
    content = gzip.decompress(raw) if filename.endswith(".gz") else raw
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    if not {"smiles", *tasks} <= set(reader.fieldnames or ()):
        raise ValueError(f"Missing MoleculeNet columns in {filename}")
    stats = Counter()
    deduplicated = {}
    with rdBase.BlockLogs():
        for row in reader:
            stats["source_rows"] += 1
            text = row["smiles"].strip()
            molecule = Chem.MolFromSmiles(text) if text else None
            if molecule is None or molecule.GetNumAtoms() == 0:
                stats["invalid_rows"] += 1
                continue
            smiles = Chem.MolToSmiles(molecule, isomericSmiles=True)
            if not smiles.isascii() or "." in smiles or not 3 <= len(smiles) <= 256:
                stats["out_of_scope_rows"] += 1
                continue
            if smiles not in deduplicated:
                deduplicated[smiles] = (scaffold_group(molecule), defaultdict(set))
            else:
                stats["duplicate_rows"] += 1
            _, labels = deduplicated[smiles]
            for task in tasks:
                value = str(row[task]).strip()
                if value in {"0", "1", "0.0", "1.0"}:
                    labels[task].add(int(float(value)))
    stats["unique_before_overlap_filter"] = len(deduplicated)
    records = []
    for smiles, (group, labels) in sorted(deduplicated.items()):
        if smiles in pretraining_smiles:
            stats["exact_pretraining_overlap"] += 1
            continue
        stats["conflicting_task_labels"] += sum(len(values) > 1 for values in labels.values())
        retained = {task: next(iter(values)) for task, values in labels.items() if len(values) == 1}
        if retained:
            records.append({"smiles": smiles, "group": group, "labels": retained})
        else:
            stats["unlabeled_molecules"] += 1
    return records, dict(stats)


def counts_for(rows):
    counts = Counter({"all": len(rows)})
    for row in rows:
        counts.update((task, label) for task, label in row["labels"].items())
    return counts


def assign_splits(records, tasks):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["group"]].append(row)
    totals = counts_for(records)
    assigned = {split: Counter() for split in SPLITS}
    splits = {split: [] for split in SPLITS}

    def cost(split, fraction, added):
        result = 0
        for key, count in added.items():
            capacity = totals[key] * fraction
            previous = assigned[split][key] - capacity
            result += (2 * previous * count + count * count) / (capacity + 1)
        return result

    for _, rows in sorted(grouped.items(), key=lambda pair: (-len(pair[1]), sha256(pair[0].encode()))):
        added = counts_for(rows)
        candidates = zip(SPLITS, SPLIT_WEIGHTS, strict=True)
        split, _ = min(candidates, key=lambda candidate: cost(*candidate, added))
        assigned[split].update(added)
        splits[split].extend(rows)
    for split in SPLITS:
        for task in tasks:
            if any(not assigned[split][task, label] for label in (0, 1)):
                raise ValueError(f"{split} lacks both classes for {task}")
    return splits


def alternate_pairs(test_smiles, limit=REPRESENTATION_COUNT, *, minimum=2):
    pairs = []
    for index, smiles in enumerate(test_smiles):
        molecule = Chem.MolFromSmiles(smiles)
        variants = Chem.MolToRandomSmilesVect(molecule, 5, randomSeed=SEED + index, isomericSmiles=True)
        for alternate in variants:
            if alternate == smiles or len(alternate.encode()) > 256:
                continue
            restored = Chem.MolFromSmiles(alternate)
            if restored is None or Chem.MolToSmiles(restored, isomericSmiles=True) != smiles:
                raise ValueError("Random serialization changed the canonical molecule")
            pairs.append({"canonical": smiles, "alternate": alternate})
            break
        if len(pairs) == limit:
            break
    if len(pairs) < minimum:
        raise ValueError("Need at least two distinct alternate-serialization pairs")
    return pairs


def prepare(chembl_manifest, output, data_dir=None):
    """Write the fixed downstream manifest from official CSVs or a supplied local mirror."""
    raw_manifest = Path(chembl_manifest).read_bytes()
    splits = json.loads(raw_manifest)["splits"]
    pretraining_smiles = {row["smiles"] for row in splits["train"]}
    pretraining_groups = {row["group"] for row in splits["train"]}
    eval_groups = {row["group"] for row in splits["test"]}
    if pretraining_groups & eval_groups:
        raise ValueError("ChEMBL train and test scaffold groups overlap")
    datasets = {}
    for name, (filename, tasks) in SOURCES.items():
        if data_dir is None:
            with urlopen(DATA_URL + filename, timeout=60) as response:
                raw = response.read()
        else:
            raw = (Path(data_dir) / filename).read_bytes()
        records, stats = parse_properties(raw, filename, tasks, pretraining_smiles)
        assigned = assign_splits(records, tasks)
        counts = {}
        for split, rows in assigned.items():
            labels = counts_for(rows)
            for row in rows:
                row["pretraining_scaffold_seen"] = row["group"] in pretraining_groups
            counts[split] = {
                "molecules": len(rows), "groups": len({row["group"] for row in rows}),
                "pretraining_scaffold_overlap_molecules": sum(row["pretraining_scaffold_seen"] for row in rows),
                "classes": {task: [labels[task, 0], labels[task, 1]] for task in tasks},
            }
        datasets[name] = dict(source=DATA_URL + filename, source_sha256=sha256(raw), tasks=list(tasks),
                              filters=stats, counts=counts, splits=assigned)
    pairs = alternate_pairs([row["smiles"] for row in splits["test"]])
    metadata = dict(version=1, rdkit=rdBase.rdkitVersion, seed=SEED, chembl_manifest_sha256=sha256(raw_manifest),
                    chembl_training_unique=len(pretraining_smiles), representation_source="chembl_test",
                    representation_count=len(pairs),
                    datasets={name: {key: value for key, value in data.items() if key != "splits"}
                              for name, data in datasets.items()})
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, metadata | {"datasets": datasets, "representation_pairs": pairs})
    return metadata


def binary_metrics(labels, scores):
    positives, negatives = sum(labels), len(labels) - sum(labels)
    if not positives or not negatives:
        return dict(count=len(labels), positives=positives, auroc=None,
                    average_precision_positive=None, average_precision_negative=None)

    def ranking(values, predictions):
        positive_count = sum(values)
        tp = fp = auc_area = precision_area = 0
        previous_tp = 0
        for _, tied in groupby(sorted(zip(predictions, values), reverse=True), key=lambda pair: pair[0]):
            flags = [flag for _, flag in tied]
            tp += sum(flags)
            fp_delta = len(flags) - sum(flags)
            fp += fp_delta
            auc_area += fp_delta * (previous_tp + tp) / 2
            precision_area += (tp - previous_tp) * tp / (tp + fp)
            previous_tp = tp
        return auc_area / (positive_count * (len(values) - positive_count)), precision_area / positive_count

    auc, average_precision = ranking(labels, scores)
    _, negative_precision = ranking([1 - value for value in labels], [-score for score in scores])
    return dict(count=len(labels), positives=positives, auroc=auc,
                average_precision_positive=average_precision, average_precision_negative=negative_precision)


def states(model, smiles, device):
    """Read the last SMILES byte state, which has seen the complete causal prefix."""
    ids, _, offsets, longest = packed(smiles, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        encoded, _ = model.backbone(model.embeddings(ids), cu_seqlens=offsets, max_seqlen=longest)
    return encoded[(offsets[1:] - 1).long()].float()


@torch.no_grad()
def encode_records(model, smiles, device):
    model.eval()
    return torch.cat([states(model, rows, device) for rows in batches(smiles, ENCODE_BATCH)])


def serialization_metrics(canonical, alternate):
    scores = F.normalize(alternate, dim=-1) @ F.normalize(canonical, dim=-1).T
    matched = scores.diag()
    off_diagonal = ~torch.eye(len(scores), dtype=torch.bool, device=scores.device)
    # Ties are ambiguous and compete with the correct molecule in retrieval.
    ranks = 1 + ((scores >= matched[:, None]) & off_diagonal).sum(dim=1)
    return dict(
        pairs=len(scores),
        paired_cosine=float(matched.mean()),
        unpaired_cosine=float(scores[off_diagonal].mean()),
        cosine_gap=float(matched.mean() - scores[off_diagonal].mean()),
        retrieval_top1=float((ranks == 1).float().mean()),
        retrieval_mean_reciprocal_rank=float(ranks.float().reciprocal().mean()),
    )


def assert_budget(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Reached the downstream runtime deadline")


def print_stage(name, dataset, task, mode, metrics):
    auc = metrics["test"]["all"]["auroc"]
    print(f"{name} {dataset}/{task} {mode}: AUROC {auc:.4f}", flush=True)


def evaluate_binary(head, rows, features, model, device, task):
    head.eval()
    with torch.no_grad():
        if features is None:
            features = encode_records(model, [row["smiles"] for row in rows], device)
        scores = head(features).flatten().tolist()
    target = [row["labels"][task] for row in rows]
    novel = [i for i, row in enumerate(rows) if not row["pretraining_scaffold_seen"]]
    return {
        "all": binary_metrics(target, scores),
        "pretraining_scaffold_unseen": binary_metrics([target[i] for i in novel], [scores[i] for i in novel]),
    }


def fit_task(model, rows, task, mode, device, deadline, cached=None):
    """Run one model-independent, fixed update budget for a single endpoint."""
    frozen = mode == "frozen"
    steps = PROBE_STEPS if frozen else TUNE_STEPS
    width = model.config.d_model[0]
    torch.manual_seed(SEED)
    head = torch.nn.Linear(width, 1, device=device)
    parameters = [{"params": head.parameters(), "lr": 0.003 if frozen else 0.001}]
    if not frozen:
        parameters.append({"params": model.parameters(), "lr": 0.00002})
    optimizer = torch.optim.AdamW(parameters)
    train = rows["train"]
    labels = torch.tensor([row["labels"][task] for row in train], dtype=torch.float32, device=device)
    weight = (len(train) - labels.sum()) / labels.sum()
    model.train(not frozen)
    losses = []
    order = list(range(len(train)))
    rng = random.Random(SEED)
    rng.shuffle(order)
    cursor = 0
    for _ in range(steps):
        assert_budget(deadline)
        if cursor == len(order):
            rng.shuffle(order)
            cursor = 0
        indices = order[cursor:cursor + ENCODE_BATCH]
        cursor += len(indices)
        optimizer.zero_grad(set_to_none=True)
        if frozen:
            value = cached["train"][indices]
        else:
            value = states(model, [train[index]["smiles"] for index in indices], device)
        scores = head(value).flatten()
        loss = F.binary_cross_entropy_with_logits(scores, labels[indices], pos_weight=weight)
        loss.backward()
        if not frozen:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.detach())
    loss_curve = torch.stack(losses).cpu()
    if not torch.isfinite(loss_curve).all():
        raise RuntimeError(f"Non-finite downstream {mode} loss for {task}")
    result = dict(updates=steps, loss_first_16=float(loss_curve[:16].mean()),
                  loss_last_16=float(loss_curve[-16:].mean()))
    for split in ("validation", "test"):
        result[split] = evaluate_binary(head, rows[split], cached[split] if frozen else None, model, device, task)
    return result


def load_model(checkpoint, name, manifest_hash, device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = payload["identity"]
    model_name = name.rsplit("-", 1)[0]
    if identity["name"] != model_name or identity["manifest_sha256"] != manifest_hash:
        raise ValueError(f"Checkpoint identity mismatch for {name}")
    depth = 0 if model_name == "uncompressed" else 2
    model = create_model(depth, identity["baseline_layers"], device=device, width_scale=identity["width_scale"])
    strides = identity["strides"]
    if model_name == "fixed":
        for (_, module), stride in zip(routing_modules(model), strides, strict=True):
            module.register_forward_hook(partial(fix_boundary_selection, stride), with_kwargs=True)
    elif strides:
        raise ValueError(f"Unexpected fixed strides for {name}")
    weights = payload["model"]
    model.load_state_dict(weights)
    return model, weights, dict(identity=identity, epoch=payload["epoch"])


def evaluate(manifest, checkpoints, output, commit=None, deadline=None, checkpoint_selection=CHECKPOINTS):
    """Run the locked evaluation on the selected checkpoints and persist completed results."""
    names = tuple(checkpoint_selection)
    if not names or len(names) != len(set(names)) or set(names) - set(CHECKPOINTS):
        raise ValueError("Select one or more distinct checkpoint names")
    raw_manifest = Path(manifest).read_bytes()
    data = json.loads(raw_manifest)
    manifest_hash = data["chembl_manifest_sha256"]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(dataset_manifest_sha256=sha256(raw_manifest), chembl_manifest_sha256=manifest_hash,
                    protocol=dict(seed=SEED, batch_size=ENCODE_BATCH, frozen_steps=PROBE_STEPS,
                                  fine_tune_steps=TUNE_STEPS, pooled_state="last_smiles_byte"),
                    dataset_counts={name: value["counts"] for name, value in data["datasets"].items()},
                    checkpoint_names=list(CHECKPOINTS))
    report = metadata | {"checkpoints": {}}
    if output.is_file():
        report = json.loads(output.read_text(encoding="utf-8"))
        if any(report[key] != value for key, value in metadata.items()):
            raise ValueError("Existing downstream results use another dataset or protocol")
    for name in names:
        if name in report["checkpoints"]:
            continue
        assert_budget(deadline)
        checkpoint = Path(checkpoints) / f"{name}.pt"
        model, weights, result = load_model(checkpoint, name, manifest_hash, DEVICE)
        pairs = data["representation_pairs"]
        canonical = encode_records(model, [pair["canonical"] for pair in pairs], DEVICE)
        alternate = encode_records(model, [pair["alternate"] for pair in pairs], DEVICE)
        result["representation_consistency"] = serialization_metrics(canonical, alternate)
        result["properties"] = {}
        for dataset, dataset_info in data["datasets"].items():
            model.load_state_dict(weights)
            result["properties"][dataset] = {}
            all_splits = dataset_info["splits"]
            feature_cache = {split: encode_records(model, [row["smiles"] for row in rows], DEVICE)
                             for split, rows in all_splits.items()}
            for task in dataset_info["tasks"]:
                selected = {split: [i for i, row in enumerate(rows) if task in row["labels"]]
                            for split, rows in all_splits.items()}
                rows = {split: [all_splits[split][i] for i in indexes] for split, indexes in selected.items()}
                cached = {split: feature_cache[split][indexes] for split, indexes in selected.items()}
                frozen = fit_task(model, rows, task, "frozen", DEVICE, deadline, cached)
                print_stage(name, dataset, task, "frozen", frozen)
                model.load_state_dict(weights)
                tuned = fit_task(model, rows, task, "fine_tuned", DEVICE, deadline)
                print_stage(name, dataset, task, "fine_tuned", tuned)
                result["properties"][dataset][task] = {"frozen": frozen, "fine_tuned": tuned}
        report["checkpoints"][name] = result
        write_json(output, report)
        if commit is not None:
            commit()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    make = modes.add_parser("prepare")
    make.add_argument("--chembl", type=Path, required=True)
    make.add_argument("--data-dir", type=Path)
    make.add_argument("--output", type=Path, required=True)
    run = modes.add_parser("evaluate")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--checkpoints", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--checkpoint", action="append", choices=CHECKPOINTS)
    args = parser.parse_args()
    if args.mode == "prepare":
        print(json.dumps(prepare(args.chembl, args.output, args.data_dir), indent=2))
    else:
        evaluate(args.manifest, args.checkpoints, args.output, checkpoint_selection=args.checkpoint or CHECKPOINTS)


if __name__ == "__main__":
    main()
