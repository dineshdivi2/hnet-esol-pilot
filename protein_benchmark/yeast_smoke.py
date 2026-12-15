"""Audit a small, curated baker's yeast fixture with no training or GPU use."""

import csv
from dataclasses import asdict
import hashlib
import io
from itertools import combinations
import json
from urllib.parse import urlencode
from urllib.request import urlopen

from Bio.Align import PairwiseAligner, substitution_matrices

from .protocol import SPLITS, Record, audit_manifest


GROUPS = {
    "ribosomal_s3": ("train", ("RPS3",)),
    "ribosomal_s5": ("train", ("RPS5",)),
    "actin": ("train", ("ACT1", "ARP1")),
    "tubulin": ("train", ("TUB1", "TUB2", "TUB3")),
    "phosphofructokinase": ("train", ("PFK1", "PFK2")),
    "cdc48": ("train", ("CDC48",)),
    "ribosomal_l24": ("validation", ("RPL24A", "RPL24B")),
    "ribosomal_l13": ("validation", ("RPL13A", "RPL13B")),
    "enolase": ("validation", ("ENO1", "ENO2")),
    "alcohol_dehydrogenase": ("validation", ("ADH1",)),
    "hsp70": ("validation", ("SSA1", "SSA2")),
    "hsp90": ("validation", ("HSP82", "HSC82")),
    "ribosomal_s8": ("test", ("RPS8A", "RPS8B")),
    "ribosomal_l9": ("test", ("RPL9A", "RPL9B")),
    "phosphoglycerate_kinase": ("test", ("PGK1",)),
    "glyceraldehyde_phosphate_dehydrogenase": ("test", ("TDH1", "TDH2", "TDH3")),
    "translation_initiation_gcd1": ("test", ("GCD1",)),
    "glycyl_trna_synthetase": ("test", ("GRS1",)),
}
EXPECTED_BANDS = {"1–255", "256–511", "512–1023"}


def fetch_fixture():
    gene_groups = {gene: (family, split) for family, (split, genes) in GROUPS.items() for gene in genes}
    gene_query = " OR ".join(f"gene_exact:{gene}" for gene in gene_groups)
    query = f"reviewed:true AND organism_id:559292 AND ({gene_query})"
    params = urlencode(dict(query=query, format="tsv", fields="accession,gene_primary,sequence", size=100))
    with urlopen(f"https://rest.uniprot.org/uniprotkb/search?{params}", timeout=20) as response:
        release = response.headers.get("x-uniprot-release")
        if response.headers.get("Link"):
            raise ValueError("Unexpected pagination for the curated fixture")
        rows = list(csv.DictReader(io.StringIO(response.read().decode()), delimiter="\t"))

    records = {}
    for row in rows:
        gene = row["Gene Names (primary)"]
        if gene in gene_groups:
            if gene in records:
                raise ValueError(f"Multiple records for primary gene {gene}")
            family, split = gene_groups[gene]
            records[gene] = Record(row["Entry"], family, split, row["Sequence"])
    if records.keys() != gene_groups.keys():
        raise ValueError(f"Missing primary genes: {sorted(gene_groups.keys() - records.keys())}")
    return release, [records[gene] for gene in sorted(records)]


def sequence_alignments(records, *, cross_split_only):
    aligner = PairwiseAligner(mode="local", substitution_matrix=substitution_matrices.load("BLOSUM62"),
                              open_gap_score=-11, extend_gap_score=-1)
    for left, right in combinations(records, 2):
        if cross_split_only and left.split == right.split:
            continue
        alignments = aligner.align(left.sequence, right.sequence)
        if alignments.score <= 0:
            yield dict(left=left.accession, right=right.accession, identity=0,
                       left_coverage=0, right_coverage=0)
            continue
        alignment = alignments[0]
        left_span, right_span = alignment.coordinates[:, -1] - alignment.coordinates[:, 0]
        yield dict(left=left.accession, right=right.accession,
                   identity=alignment.counts().identities / alignment.length,
                   left_coverage=int(left_span) / len(left.sequence),
                   right_coverage=int(right_span) / len(right.sequence))


def main():
    release, records = fetch_fixture()
    report = audit_manifest(records, sequence_alignments(records, cross_split_only=True))
    family_counts = report["family_counts_by_split_and_length"]
    report["coverage_gaps"] = {
        split: sorted(band for band in EXPECTED_BANDS if family_counts.get(split, {}).get(band, 0) < 2)
        for split in sorted(SPLITS)
    }
    lengths = [len(record.sequence) for record in records]
    manifest_bytes = json.dumps([asdict(record) for record in records], sort_keys=True).encode()
    print(json.dumps(dict(uniprot_release=release, records=len(records), length_range=[min(lengths), max(lengths)],
                          manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), audit=report),
                     indent=2, sort_keys=True))
    split_failures = ("missing_splits", "cross_split_families", "cross_split_exact_sequences",
                      "cross_split_alignment_hits")
    return int(any(report[key] for key in split_failures) or any(report["coverage_gaps"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
