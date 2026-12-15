"""CPU checks shared by the bidirectional masked-residue benchmark arms."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import random


RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")
SPLITS = {"train", "validation", "test"}


@dataclass(frozen=True)
class Record:
    accession: str
    family: str
    split: str
    sequence: str


def length_bin(length):
    if length < 256:
        return "1–255"
    if length < 512:
        return "256–511"
    if length < 1024:
        return "512–1023"
    return "1024+"


def audit_manifest(records, alignments=None, *, identity=0.30, shorter_coverage=0.80):
    by_id = {}
    family_splits = defaultdict(set)
    sequence_splits = defaultdict(set)
    counts = defaultdict(Counter)
    families_by_length = defaultdict(lambda: defaultdict(set))
    for record in records:
        if (not record.accession or not record.family or record.split not in SPLITS
                or not record.sequence or set(record.sequence) - RESIDUES):
            raise ValueError(f"Invalid manifest record: {record.accession!r}")
        if record.accession in by_id:
            raise ValueError(f"Duplicate accession: {record.accession}")
        by_id[record.accession] = record
        family_splits[record.family].add(record.split)
        sequence_splits[record.sequence].add(record.split)
        bucket = length_bin(len(record.sequence))
        counts[record.split][bucket] += 1
        families_by_length[record.split][bucket].add(record.family)

    if not 0 < identity <= 1 or not 0 < shorter_coverage <= 1:
        raise ValueError("Alignment thresholds must be in (0, 1]")
    cross_split_hits = set()
    checked = 0
    if alignments is not None:
        for row in alignments:
            left = by_id[row["left"]]
            right = by_id[row["right"]]
            values = tuple(float(row[key]) for key in ("identity", "left_coverage", "right_coverage"))
            if not all(0 <= value <= 1 for value in values):
                raise ValueError("Alignment identity and coverages must be fractions in [0, 1]")
            observed_identity, left_coverage, right_coverage = values
            if len(left.sequence) < len(right.sequence):
                observed_coverage = left_coverage
            elif len(left.sequence) > len(right.sequence):
                observed_coverage = right_coverage
            else:
                observed_coverage = max(left_coverage, right_coverage)
            if left.split != right.split:
                checked += 1
                if observed_identity >= identity and observed_coverage >= shorter_coverage:
                    cross_split_hits.add(tuple(sorted((left.accession, right.accession))))

    return {
        "counts_by_split_and_length": dict(counts),
        "family_counts_by_split_and_length": {
            split: {bucket: len(families) for bucket, families in bins.items()}
            for split, bins in families_by_length.items()
        },
        "families_by_split": {
            split: sum(split in splits for splits in family_splits.values()) for split in sorted(SPLITS)
        },
        "missing_splits": sorted(SPLITS - counts.keys()),
        "cross_split_families": sorted(family for family, splits in family_splits.items() if len(splits) > 1),
        "cross_split_exact_sequences": sum(len(splits) > 1 for splits in sequence_splits.values()),
        "alignment_rows_checked": checked if alignments is not None else None,
        "cross_split_alignment_hits": sorted(cross_split_hits) if alignments is not None else None,
        "identity_threshold": identity,
        "shorter_coverage_threshold": shorter_coverage,
    }


def masked_example(record, mask_seed, fraction=0.15):
    """Return the model input separately from the loss positions and labels."""
    if not record.sequence or not 0 < fraction < 1:
        raise ValueError("Expected a nonempty sequence and a mask fraction in (0, 1)")
    key = json.dumps([mask_seed, record.accession], separators=(",", ":")).encode()
    rng = random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))
    count = max(1, round(fraction * len(record.sequence)))
    positions = tuple(sorted(rng.sample(range(len(record.sequence)), count)))
    inputs = list(record.sequence)
    labels = tuple(inputs[position] for position in positions)
    for position in positions:
        inputs[position] = "?"
    return "".join(inputs), positions, labels


def fixed_starts(length, chunks):
    """Return the starts of exactly `chunks` contiguous, nonempty spans."""
    if not 1 <= chunks <= length:
        raise ValueError("Chunk count must be between one and the sequence length")
    return tuple(index * length // chunks for index in range(chunks))


def compression_by_length(rows):
    """Aggregate paired (unpacked residue count, learned chunks, fixed chunks) rows."""
    totals = defaultdict(Counter)
    for length, learned, fixed in rows:
        if not 1 <= learned <= length or not 1 <= fixed <= length:
            raise ValueError("Each arm must have between one and length chunks")
        totals[length_bin(length)].update(residues=length, learned=learned, fixed=fixed, sequences=1)
    return {
        bucket: dict(total, learned_ratio=total["residues"] / total["learned"],
                     fixed_ratio=total["residues"] / total["fixed"],
                     relative_chunk_gap=(total["learned"] - total["fixed"]) / total["fixed"])
        for bucket, total in sorted(totals.items())
    }


def read_tsv(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="TSV with accession, family, split, sequence")
    parser.add_argument("--alignments", help="Optional TSV of alignment hits")
    args = parser.parse_args()
    report = audit_manifest(
        (Record(**row) for row in read_tsv(args.manifest)),
        read_tsv(args.alignments) if args.alignments else None,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if any(report[key] for key in ("missing_splits", "cross_split_families",
                                   "cross_split_exact_sequences", "cross_split_alignment_hits")):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
