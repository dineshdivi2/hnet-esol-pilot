"""Audit a small, curated baker's yeast fixture with no training or GPU use."""

import csv
import io
from itertools import combinations
import json
from urllib.parse import urlencode
from urllib.request import urlopen

from Bio.Align import PairwiseAligner, substitution_matrices

from .protocol import Record, audit_manifest


GROUPS = {
    "actin": ("train", ("ACT1", "ARP1")),
    "tubulin": ("train", ("TUB1", "TUB2", "TUB3")),
    "hsp70": ("validation", ("SSA1", "SSA2")),
    "hsp90": ("validation", ("HSP82", "HSC82")),
    "phosphoglycerate_kinase": ("test", ("PGK1",)),
    "glyceraldehyde_phosphate_dehydrogenase": ("test", ("TDH1", "TDH2", "TDH3")),
}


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
    return release, list(records.values())


def cross_split_alignments(records):
    aligner = PairwiseAligner(mode="local", substitution_matrix=substitution_matrices.load("BLOSUM62"),
                              open_gap_score=-11, extend_gap_score=-1)
    for left, right in combinations(records, 2):
        if left.split == right.split:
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
    report = audit_manifest(records, cross_split_alignments(records))
    lengths = [len(record.sequence) for record in records]
    print(json.dumps(dict(uniprot_release=release, records=len(records), length_range=[min(lengths), max(lengths)],
                          audit=report), indent=2, sort_keys=True))
    return int(any(report[key] for key in ("missing_splits", "cross_split_families",
                                           "cross_split_exact_sequences", "cross_split_alignment_hits")))


if __name__ == "__main__":
    raise SystemExit(main())
