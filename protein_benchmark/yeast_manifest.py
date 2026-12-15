"""Build the family-separated benchmark from reviewed yeast housekeeping records."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, replace
import hashlib
import io
import json
from pathlib import Path
import random
from statistics import median
from urllib.parse import urlencode
from urllib.request import urlopen

from .protocol import RESIDUES, Record, audit_manifest, length_bin
from .yeast_smoke import EXPECTED_BANDS, sequence_alignments


QUERY = "reviewed:true AND organism_id:559292 AND (go:0006412 OR go:0006096 OR go:0006099 OR go:0006098)"


def download_records():
    params = urlencode(dict(query=QUERY, format="tsv", fields="accession,sequence,protein_families", size=500))
    with urlopen(f"https://rest.uniprot.org/uniprotkb/search?{params}", timeout=30) as response:
        if response.headers.get("Link"):
            raise ValueError("The pinned benchmark query exceeded one page")
        release = response.headers.get("x-uniprot-release")
        rows = list(csv.DictReader(io.StringIO(response.read().decode()), delimiter="\t"))
    unique = {}
    for row in sorted(rows, key=lambda item: item["Entry"]):
        accession, sequence = row["Entry"], row["Sequence"]
        if sequence and not set(sequence) - RESIDUES:
            family = row["Protein families"].split(",", 1)[0].strip() or accession
            unique.setdefault(sequence, Record(accession, family, "", sequence))
    return release, len(rows), list(unique.values())


def partition(records, alignments=None):
    components = {record.accession: record.accession for record in records}

    def root(accession):
        while components[accession] != accession:
            components[accession] = components[components[accession]]
            accession = components[accession]
        return accession

    representatives = {}
    for record in records:
        first = representatives.setdefault(record.family, record.accession)
        components[root(record.accession)] = root(first)

    lengths = {record.accession: len(record.sequence) for record in records}
    aligned = list(sequence_alignments(records, cross_split_only=False) if alignments is None else alignments)
    for row in aligned:
        left, right = row["left"], row["right"]
        coverage = [row[f"{side}_coverage"] for side, accession in (("left", left), ("right", right))
                    if lengths[accession] == min(lengths[left], lengths[right])]
        if row["identity"] >= 0.30 and max(coverage) >= 0.80:
            first, last = sorted((root(left), root(right)))
            components[last] = first

    groups = defaultdict(list)
    for record in records:
        groups[root(record.accession)].append(record)
    bins = defaultdict(list)
    for family, members in sorted(groups.items()):
        bins[length_bin(median([len(record.sequence) for record in members]))].append((family, members))
    rng = random.Random(107)
    assigned = []
    for _, families in sorted(bins.items()):
        rng.shuffle(families)
        held = max(1, round(0.15 * len(families))) if len(families) >= 3 else 0
        for index, (family, members) in enumerate(families):
            split = "validation" if index < held else "test" if index < 2 * held else "train"
            assigned.extend(replace(record, family=family, split=split) for record in members)
    return sorted(assigned, key=lambda record: record.accession), aligned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the TSV manifest and JSON audit")
    args = parser.parse_args()
    release, returned, records = download_records()
    records, alignments = partition(records)
    report = audit_manifest(records, alignments)
    failures = ("missing_splits", "cross_split_families", "cross_split_exact_sequences", "cross_split_alignment_hits")
    if any(report[key] for key in failures):
        raise RuntimeError(f"Split audit failed: {report}")
    counts = report["family_counts_by_split_and_length"]
    gaps = {split: sorted(band for band in EXPECTED_BANDS if bands.get(band, 0) < 3)
            for split, bands in counts.items()}
    if any(gaps.values()):
        raise RuntimeError(f"Expected at least three families per primary band: {gaps}")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.tsv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0])), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(map(asdict, records))
    summary = dict(query=QUERY, uniprot_release=release, downloaded_records=returned, records=len(records),
                   manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                   all_pairs_checked=len(alignments), audit=report)
    payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    (args.output / "audit.json").write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
