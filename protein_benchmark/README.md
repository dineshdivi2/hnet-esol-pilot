# Bidirectional protein benchmark

The primary comparison is learned versus fixed grouping at matched realized resolution on a bounded benchmark of housekeeping proteins from nonpathogenic model organisms. An uncompressed residue Transformer is the reference for the effect of compression. This is a bidirectional, masked-residue H-Net adaptation. Keep its encoder, expansion path, Transformer, and probe identical across routing arms.

## CPU preflight

Provide a TSV with `accession`, `family`, `split`, and `sequence`. Use stable identifiers, uppercase standard amino acids, and `train`, `validation`, or `test` for the split. Supply the alignment-search output as a second TSV with `left`, `right`, `identity`, `left_coverage`, and `right_coverage`, with the last three fields expressed as fractions.

```powershell
python -m protein_benchmark.protocol manifest.tsv --alignments alignments.tsv
python -m unittest discover -s tests -p test_protein_protocol.py -v
```

The audit counts families and sequences by split, detects cross-split family and exact-sequence overlap, and checks supplied alignment hits against 30% identity and 80% coverage of the shorter sequence. This shorter-sequence criterion detects included fragments even when they occupy a small part of a longer chain. Record the alignment tool, search settings, input digest, and search coverage beside the audit. A clean report applies to the submitted hits. With alignments omitted, the report marks the homology check as unverified.

The masking helper uses a paired seed and accession to select positions. The model receives only the masked input. Keep the loss positions and labels outside routing, pooling, skips, and any feature or cache construction. The unit test changes the hidden truth and verifies that the model input stays byte-for-byte identical. The eventual model adapter needs its own end-to-end leakage test.

Use fixed spans with a length-conditioned budget calibrated on training or validation and frozen before test. Start near five residues per deepest position. Report the actual counts by length for both arms, with padding excluded, and compare masked bits per scored residue at equal exposure and at equal GPU time. Include the cost of encoding, routing, expansion, and the output head. Use the same frozen secondary-structure probe and quantify uncertainty by held-out family.

## Verification status

The unit tests use synthetic fixtures. The paired compression fixture has an equal aggregate budget while the short and medium bins differ by −20% and +10%, respectively.

The [UniProt](https://www.uniprot.org/api-documentation/) smoke fixture used 13 reviewed baker's yeast records from release `2026_04`. A local BLOSUM62 alignment was computed for every cross-split pair, using gap opening and extension scores of −11 and −1. Across 56 pairs, none met both the identity and coverage thresholds. There were zero exact sequence or family overlaps. The train, validation, and test splits had 5, 4, and 4 records, respectively, with two families each. Validation occupies the 512–1023 residue band, while train and test occupy 256–511. This fixture tests the audit path. A benchmark manifest needs coverage across shared length bands in every split.

```powershell
python -m pip install biopython==1.88
python -m protein_benchmark.yeast_smoke
```

Before using Modal, verify the larger benchmark manifest and run the three CPU model paths with paired masks and realized counts. Model quality and throughput remain unmeasured.
