"""Precompute aligned training views and molecular annotations on CPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import random

from rdkit import rdBase

from .million_pretraining import FULL_SHA, load_splits
from .molecular_consistency import MolecularRecord, View, make_record
from .scale import SEED

RECORDS = 100_000
BATCH_SIZE = 128
DATA_VERSION = 1


def encode(record):
    return [[(view.smiles, view.spans) for view in record.views], record.adjacency, record.pairs,
            record.graph_near_pairs, record.feasible_graph_pairs]


def decode(row):
    views, adjacency, pairs, near, feasible = row
    return MolecularRecord(tuple(View(text, tuple(map(tuple, spans))) for text, spans in views),
                           tuple(adjacency), tuple(tuple(map(tuple, pair)) for pair in pairs), near, feasible)


def build(item):
    index, smiles = item
    record = make_record(smiles, random.Random(SEED + index))
    return encode(record) if record is not None else None


def prepare(manifest_dir, output, workers):
    training = load_splits(manifest_dir)["train"]
    random.Random(SEED).shuffle(training)
    partial = output.with_suffix(".partial.gz")
    count = skipped = byte_count = pair_count = 0
    with gzip.open(partial, "wt", encoding="utf-8", newline="\n", compresslevel=3) as stream:
        header = dict(version=DATA_VERSION, source_sha256=FULL_SHA, molecules=RECORDS, batch_size=BATCH_SIZE,
                      seed=SEED, rdkit=rdBase.rdkitVersion)
        stream.write(json.dumps(header, separators=(",", ":")) + "\n")
        with ProcessPoolExecutor(max_workers=workers) as executor:
            cursor = 0
            while count < RECORDS and cursor < len(training):
                # Bound the executor queue and preserve deterministic sample order.
                stop = min(cursor + 8192, len(training))
                for row in executor.map(build, enumerate(training[cursor:stop], start=cursor), chunksize=128):
                    if row is None:
                        skipped += 1
                        continue
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                    count += 1
                    byte_count += sum(len(view[0].encode()) for view in row[0])
                    pair_count += len(row[2])
                    if count == RECORDS:
                        break
                cursor = stop
                if count >= RECORDS or cursor % 32768 == 0:
                    print(f"CPU alignment: {count}/{RECORDS} usable molecules", flush=True)
        if count != RECORDS:
            raise ValueError("Insufficient unique molecules with two distinct valid views")
    partial.replace(output)
    return dict(header, excluded_without_alternate=skipped, bytes=byte_count, atom_pairs=pair_count)


def read_batches(path, *, skip=0):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        header = json.loads(next(stream))
        if any(header.get(key) != expected for key, expected in
               dict(version=DATA_VERSION, source_sha256=FULL_SHA, molecules=RECORDS, batch_size=BATCH_SIZE).items()):
            raise ValueError("Unexpected continuation schedule")
        batch = []
        count = 0
        for index, line in enumerate(stream):
            count += 1
            if index < skip * BATCH_SIZE:
                continue
            batch.append(decode(json.loads(line)))
            if len(batch) == BATCH_SIZE:
                yield batch
                batch = []
        if count != RECORDS:
            raise ValueError("Continuation schedule does not contain the expected number of molecules")
        if batch:
            yield batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    print(json.dumps(prepare(args.manifest_dir, args.output, args.workers), indent=2))


if __name__ == "__main__":
    main()
