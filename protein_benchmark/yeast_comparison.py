"""Compare the three routing arms on the audited baker's yeast fixture."""

import argparse
from collections import defaultdict
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn.functional import cross_entropy

from .forward_smoke import ForwardModel
from .protocol import Record, length_bin, read_tsv
from .training_smoke import masked_batch, step


ARMS = ("adaptive", "fixed", "uncompressed")
BATCH_SIZE = 12


def load_corpus(directory):
    manifest = directory / "manifest.tsv"
    metadata = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != metadata["manifest_sha256"]:
        raise ValueError("Manifest digest differs from the audit")
    audit = metadata["audit"]
    if any(audit[key] for key in ("missing_splits", "cross_split_families",
                                  "cross_split_exact_sequences", "cross_split_alignment_hits")):
        raise ValueError("Manifest did not pass its split audit")
    records = [Record(**row) for row in read_tsv(manifest)]
    if len(records) != metadata["records"] or len(records) > 500:
        raise ValueError("Unexpected record count for the bounded fixture")
    return metadata["manifest_sha256"], records


def make_batches(records, seed):
    rng = random.Random(seed)
    ordered = list(records)
    rng.shuffle(ordered)
    ordered.sort(key=lambda record: len(record.sequence) // 128)
    batches = []
    for _, group in groupby(ordered, key=lambda record: len(record.sequence) // 128):
        block = list(group)
        batches.extend(block[index:index + BATCH_SIZE] for index in range(0, len(block), BATCH_SIZE))
    singletons = [batch[0] for batch in batches if len(batch) == 1]
    batches = [batch for batch in batches if len(batch) > 1]
    if len(singletons) == 1:
        if not batches:
            raise ValueError("Each split needs at least two records")
        batches[-1].extend(singletons)
    elif singletons:
        batches.append(singletons)
    rng.shuffle(batches)
    return batches


@torch.inference_mode()
def evaluate(model, batches, arm, device):
    model.eval()
    totals = defaultdict(lambda: [0.0, 0, 0, 0])
    for rows in batches:
        inputs, targets = masked_batch(rows, 173, device)
        logits, boundaries, _ = model(inputs, arm)
        losses = cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        for record, starts, nll, scored in zip(rows, boundaries, losses.sum(dim=1).tolist(),
                                               targets.ne(-100).sum(dim=1).tolist()):
            if not math.isfinite(nll) or scored < 1:
                raise RuntimeError(f"Invalid masked validation loss for {record.accession}")
            length = len(record.sequence)
            for key in ("all", length_bin(length)):
                sums = totals[key]
                sums[0] += nll / math.log(2)
                sums[1] += scored
                sums[2] += length
                sums[3] += len(starts)
    return {
        key: dict(bpr=bits / scored, scored_residues=scored, residues=residues, chunks=chunks)
        for key, (bits, scored, residues, chunks) in sorted(totals.items())
    }


def compare(directory, device, epochs, seeds):
    digest, records = load_corpus(directory)
    train = [record for record in records if record.split == "train"]
    validation = [record for record in records if record.split == "validation"]
    val_batches = make_batches(validation, 173)
    cuda = device == "cuda"
    results = []
    for seed in seeds:
        for arm in ARMS:
            torch.manual_seed(seed)
            model = ForwardModel(width=32).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            train_seconds = 0.0
            updates = 0
            residues_per_pass = sum(len(record.sequence) for record in train)
            passes = []
            for epoch in range(epochs):
                model.train()
                batches = make_batches(train, seed + epoch)
                started = perf_counter()
                train_bits = 0.0
                train_scored = 0
                for rows in batches:
                    inputs, targets = masked_batch(rows, seed * 100 + epoch, device)
                    bpr, _, _ = step(model, optimizer, inputs, targets, arm)
                    scored = int(targets.ne(-100).sum().item())
                    train_bits += bpr * scored
                    train_scored += scored
                if cuda:
                    torch.cuda.synchronize()
                train_seconds += perf_counter() - started
                updates += len(batches)
                if not math.isfinite(train_bits):
                    raise RuntimeError(f"Nonfinite training loss for {arm}, seed {seed}")
                passes.append(dict(epoch=epoch + 1, cumulative_train_seconds=train_seconds,
                                   cumulative_updates=updates, cumulative_residues=(epoch + 1) * residues_per_pass,
                                   train_bpr=train_bits / train_scored,
                                   validation=evaluate(model, val_batches, arm, device)))
            results.append(dict(seed=seed, arm=arm, passes=passes,
                                peak_cuda_bytes=torch.cuda.max_memory_allocated() if cuda else None))
    return dict(manifest_sha256=digest, device=torch.cuda.get_device_name() if cuda else device,
                model_parameters=sum(p.numel() for p in model.parameters()), train_records=len(train),
                validation_records=len(validation), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(compare(args.directory, "cpu", epochs=1, seeds=(19,)), indent=2))


if __name__ == "__main__":
    main()
