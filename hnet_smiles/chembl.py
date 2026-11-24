"""Prepare deterministic, scaffold-disjoint SMILES subsets from ChEMBL chemreps."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

SOURCE = "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_36/chembl_36_chemreps.txt.gz"


def digest(value, purpose):
    return hashlib.blake2b(value.encode("utf-8"), digest_size=8, person=purpose).digest()


def candidates(source, fraction, counts):
    with gzip.open(source, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        if not {"chembl_id", "canonical_smiles"} <= set(reader.fieldnames or ()):
            raise ValueError("Expected a ChEMBL chemreps file.")
        for row in reader:
            counts["source_rows"] += 1
            if int.from_bytes(digest(row["chembl_id"], b"chembl36-source"), "big") % 1000 >= fraction:
                continue
            counts["sampled_rows"] += 1
            yield row["canonical_smiles"] or ""


def profile_batch(raw_smiles):
    counts = Counter()
    records = []
    with rdBase.BlockLogs():
        for raw in raw_smiles:
            if not raw.isascii() or not 3 <= len(raw) <= 256 or "." in raw:
                counts["filtered_input"] += 1
                continue
            mol = Chem.MolFromSmiles(raw)
            if mol is None:
                counts["invalid"] += 1
                continue
            smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
            if not 3 <= len(smiles) <= 256:
                counts["filtered_canonical"] += 1
                continue
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            group = ("scaffold:" + scaffold if scaffold else
                     "acyclic:" + Chem.MolToSmiles(mol, isomericSmiles=False))
            records.append((smiles, group))
    return records, counts


def chunks(values, size):
    while batch := list(islice(values, size)):
        yield batch


def sampled_profiles(source, fraction, counts, workers):
    batches = chunks(candidates(source, fraction, counts), 1024)
    if workers == 1:
        yield from map(profile_batch, batches)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for window in chunks(batches, workers * 4):
            yield from pool.map(profile_batch, window)


def partition(records, counts, progress=False):
    splits = {key: [] for key in ("train", "validation", "test")}
    seen = set()
    for profiles, rejected in records:
        counts.update(rejected)
        for smiles, group in profiles:
            if smiles in seen:
                counts["duplicates"] += 1
                continue
            seen.add(smiles)
            bucket = int.from_bytes(digest(group, b"chembl36-split"), "big") % 100
            split = "train" if bucket < 80 else "validation" if bucket < 90 else "test"
            splits[split].append((digest(smiles, b"chembl36-order"), smiles, group))
        if progress and len(seen) // 100_000 > counts["progress"]:
            counts["progress"] = len(seen) // 100_000
            print(f"Profiled {len(seen):,} unique structures", flush=True)
    counts.pop("progress", None)
    return splits


def write_manifest(path, ranked, limits, metadata):
    """Stream JSON without copying the million-record manifest into memory."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as output:
        binary = gzip.GzipFile(fileobj=output, mode="wb", filename="", mtime=0) if path.suffix == ".gz" else output
        with io.TextIOWrapper(binary, encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(metadata | {"limits": limits})[:-1] + ', "splits": {\n')
            for i, (key, limit) in enumerate(limits.items()):
                handle.write((",\n" if i else "") + f'"{key}": [\n')
                for j, (_, smiles, group) in enumerate(islice(ranked[key], limit)):
                    handle.write((",\n" if j else "") + json.dumps({"smiles": smiles, "group": group}))
                handle.write("\n]")
            handle.write("\n}}\n")
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-train", type=int, default=1_000_000)
    parser.add_argument("--subset-train", type=int, default=100_000)
    parser.add_argument("--evaluation", type=int, default=4096)
    parser.add_argument("--sample-per-thousand", type=int, default=650)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if not (0 < args.subset_train <= args.full_train and args.evaluation > 0 and
            0 < args.sample_per_thousand <= 1000 and args.workers > 0):
        parser.error("Use positive sizes and a valid sample rate.")
    with args.source.open("rb") as input_file:
        sha = hashlib.sha256()
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            sha.update(block)
    counts = Counter()
    splits = partition(sampled_profiles(args.source, args.sample_per_thousand, counts, args.workers),
                       counts, progress=True)
    full_limits = dict(train=args.full_train, validation=args.evaluation, test=args.evaluation)
    subset_limits = dict(full_limits, train=args.subset_train)
    available = {key: len(values) for key, values in splits.items()}
    if any(available[key] < size for key, size in full_limits.items()):
        raise ValueError(f"Insufficient candidates after filtering. Available: {available}")
    for values in splits.values():
        values.sort()
    metadata = dict(source=SOURCE, source_sha256=sha.hexdigest(), rdkit=rdBase.rdkitVersion,
                    sample_per_thousand=args.sample_per_thousand, available=available, counts=dict(counts))
    args.output.mkdir(parents=True, exist_ok=True)
    write_manifest(args.output / "manifest-full.json.gz", splits, full_limits, metadata)
    write_manifest(args.output / "manifest.json", splits, subset_limits, metadata)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
