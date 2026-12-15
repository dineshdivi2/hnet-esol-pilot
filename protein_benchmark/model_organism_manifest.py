"""Audit reviewed housekeeping proteins from three nonpathogenic model organisms."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import parasail

from .protocol import RESIDUES, Record, audit_manifest
from .yeast_manifest import partition


TAXA = {559292: "baker's yeast", 3702: "Arabidopsis", 6239: "C. elegans"}
TERMS = ("0006412", "0006096", "0006099", "0006098", "0006457", "0008380")


def download():
    candidates, sources, releases = [], {}, set()
    terms = " OR ".join(f"go:{term}" for term in TERMS)
    for taxon in TAXA:
        query = f"reviewed:true AND organism_id:{taxon} AND length:[256 TO 1024] AND ({terms})"
        params = urlencode(dict(query=query, format="tsv", fields="accession,sequence,protein_families"))
        with urlopen(f"https://rest.uniprot.org/uniprotkb/stream?{params}", timeout=40) as response:
            releases.add(response.headers.get("x-uniprot-release"))
            rows = list(csv.DictReader(io.StringIO(response.read().decode()), delimiter="\t"))
        sources[taxon] = dict(query=query, candidates=len(rows))
        for row in rows:
            accession, sequence = row["Entry"], row["Sequence"]
            if 256 <= len(sequence) <= 1024 and not (set(sequence) - RESIDUES):
                family = row["Protein families"].split(",", 1)[0].strip() or accession
                candidates.append((Record(accession, family, "", sequence), taxon))
    if len(releases) != 1 or None in releases:
        raise ValueError("All records must come from the same identifiable UniProt release")
    unique = {}
    for record, taxon in sorted(candidates, key=lambda item: item[0].accession):
        unique.setdefault(record.sequence, (record, taxon))
    rows = [record for record, _ in unique.values()]
    if len(rows) > 1200:
        raise ValueError("Corpus exceeds the bounded benchmark size")
    return releases.pop(), sources, rows, {record.accession: taxon for record, taxon in unique.values()}


def qualified_pairs(records):
    checked = 0
    for index, left in enumerate(records):
        profile = parasail.profile_create_16(left.sequence, parasail.blosum62)
        for right in records[index + 1:]:
            result = parasail.sw_trace_striped_profile_16(profile, right.sequence, 11, 1)
            checked += 1
            if result.saturated:
                raise RuntimeError("SIMD alignment score saturated")
            if result.score <= 0:
                continue
            shorter = min(len(left.sequence), len(right.sequence))
            short_end = max(end for end, length in ((result.end_query, len(left.sequence)),
                                                     (result.end_ref, len(right.sequence))) if length == shorter)
            if short_end + 1 < 0.8 * shorter:
                continue
            query, reference = result.traceback.query, result.traceback.ref
            if len(query) < 0.8 * shorter:
                continue
            identity = sum(a == b for a, b in zip(query, reference)) / len(query)
            if identity < 0.30:
                continue
            coverage = [len(seq.replace("-", "")) / length for seq, length in
                        ((query, len(left.sequence)), (reference, len(right.sequence)))]
            if max(value for value, length in zip(coverage, (len(left.sequence), len(right.sequence)))
                   if length == shorter) >= 0.80:
                yield dict(left=left.accession, right=right.accession, identity=identity,
                           left_coverage=coverage[0], right_coverage=coverage[1])
        if (index + 1) % 200 == 0 or index + 1 == len(records):
            print(f"Aligned {checked:,} pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    release, sources, records, taxa = download()
    print(f"Auditing {len(records)} unique sequences", flush=True)
    records, hits = partition(records, qualified_pairs(records))
    report = audit_manifest(records, hits)
    splits = Counter(record.split for record in records)
    per_split_taxa = {split: dict(Counter(taxa[record.accession] for record in records if record.split == split))
                      for split in splits}
    failures = ("missing_splits", "cross_split_families", "cross_split_exact_sequences", "cross_split_alignment_hits")
    if any(report[key] for key in failures) or any(set(counts) != TAXA.keys() for counts in per_split_taxa.values()):
        raise ValueError("Family and organism coverage checks failed")
    if any(min(bands.get(band, 0) for band in ("256–511", "512–1023")) < 3
           for bands in report["family_counts_by_split_and_length"].values()):
        raise ValueError("Expected at least three families in both primary length bands")
    total_pairs = len(records) * (len(records) - 1) // 2
    cross_pairs = total_pairs - sum(size * (size - 1) // 2 for size in splits.values())
    report["alignment_rows_checked"] = cross_pairs
    args.directory.mkdir(parents=True, exist_ok=True)
    manifest = args.directory / "manifest.tsv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0])), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(map(asdict, records))
    summary = dict(uniprot_release=release, sources=sources, records=len(records), splits=dict(splits),
                   taxon_counts_by_split=per_split_taxa, all_pairs_checked=total_pairs, qualifying_pairs=len(hits),
                   alignment=f"Parasail {parasail.__version__} local BLOSUM62, gap open 11, extension 1",
                   manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), audit=report)
    payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    (args.directory / "audit.json").write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
