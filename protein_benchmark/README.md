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

The expanded [UniProt](https://www.uniprot.org/api-documentation/) fixture used 31 reviewed baker's yeast proteins from release `2026_04`, spanning 155–987 residues. Train, validation, and test had 10, 11, and 10 records. Each split had two families in each of the 1–255, 256–511, and 512–1023 bands. A local BLOSUM62 alignment was computed for every cross-split pair, using gap opening and extension scores of −11 and −1. None of the 320 pairs met both the identity and coverage thresholds. The audit also found zero exact-sequence and family overlaps. The manifest SHA-256 was `e765df36e45cbf9fc95ad6477cadb30345d221ff9ffcfdf6df026cc6bcf4261f`.

```powershell
python -m pip install biopython==1.88
python -m protein_benchmark.yeast_smoke
python -m protein_benchmark.forward_smoke
python -m protein_benchmark.forward_smoke --yeast
```

The PyTorch CPU smoke uses one bidirectional compression stage, local convolution, span mean pooling, and expansion back to residue positions. The adaptive path ranks boundaries with an untrained scorer and selects an exact length-based budget, shared by the fixed path. The uncompressed path processes every residue. All three paths passed checks for finite masked loss, padding isolation, and unchanged logits and boundaries after altering masked targets.

On the yeast fixture, all paths scored the same 2,019 masked positions. Both compressed paths used exactly 393, 954, and 1,351 deep positions in the respective bands (4.97–4.99× compression). The uncompressed path used 13,441 positions in total. These forward checks used shared, untrained weights. The fixture leaves the 1024+ band uncovered and establishes no model quality or throughput result.

## Optimizer preflight

During the training smoke, the adaptive arm samples exactly the allotted number of cuts without replacement. It adds the detached per-sequence prediction cost, centered against the other sequences in the batch, times the log probability of the sampled cut order. This gives the scorer a gradient while the regular masked-residue loss trains the network through the selected spans. The fixed and uncompressed controls use the same initial weights and masks and leave the scorer untouched.

```powershell
python -m protein_benchmark.training_smoke
python -m protein_benchmark.training_smoke --yeast
python -m modal run -m protein_benchmark.modal_training_smoke
```

Both CPU runs passed two optimizer steps per arm, including on the 10 reviewed yeast training records. The adaptive router received finite gradients and changed its weights. The two compressed arms used identical chunk counts on both updates. The Modal preflight uses only the synthetic fixture, one L4 worker, no retries, and a 120-second execution timeout. It verifies GPU optimizer plumbing. A model-quality comparison still needs a larger split, held-out evaluation, and independent seeds.

### Observed L4 result

The first attempt stopped before GPU allocation because the Modal image builder rejected Python 3.10. The Python 3.11 retry completed all six optimizer steps. The adaptive router's gradient norms were 66.15 and 44.41, and its weights changed. Both compressed arms used 32, 72, and 129 chunks for the three sequences on both updates. Peak allocated CUDA memory was 19.65 MiB across this small preflight. The losses are synthetic training diagnostics. [Raw result](../results/protein-routing-l4-smoke.json) · [Modal run](https://modal.com/apps/dineshdivi377/main/ap-yplVVPoraRrOqFOKu06fxV)

## Reviewed yeast comparison

The bounded corpus uses reviewed S288C records annotated to translation, glycolysis, the TCA cycle, or the pentose phosphate pathway. Preprocessing deduplicates exact sequences and joins both shared UniProt family annotations and sequence pairs that pass the fixture's local alignment thresholds. A deterministic split assigns entire resulting components within median-length bands. The manifest audit checks cross-split hits again on the same all-pair alignment set. [UniProt query fields](https://www.uniprot.org/help/query-fields)

```powershell
python -m protein_benchmark.yeast_manifest "$env:TEMP/yeast-benchmark"
python -m protein_benchmark.yeast_comparison "$env:TEMP/yeast-benchmark"
python -m modal run -m protein_benchmark.modal_yeast_comparison --manifest-dir "$env:TEMP/yeast-benchmark" --output results/protein-yeast-l4.json
```

The Modal comparison uses a single L4 worker and three passes per arm at each of three paired seeds. Compared arms see the same sequence order, training masks, and optimizer updates within each seed. Validation uses a fixed mask over all runs. Results report masked bits per residue, realized chunks by length band, training-loop duration, and peak allocated CUDA memory. The test split is reserved. This compact experiment measures early validation behavior on a single organism with a one-stage, small-width model.

### Observed comparison

UniProt release `2026_04` returned 449 candidates. Deduplication and residue validation retained 427 sequences in 222 family groups. The split has 243 training, 138 validation, and 46 reserved test sequences. There were 90,951 pairwise alignments, including 51,060 cross-split pairs. No cross-split hit met the audit's joint identity and coverage thresholds. Validation has five family groups in the 512–1023 band and two in the 1024+ band. [Manifest audit](../results/protein-yeast-manifest-audit.json)

| Arm | Validation BPR after pass 3, mean ± seed SD | Mean train-loop seconds | Max peak CUDA allocation |
| --- | ---: | ---: | ---: |
| Adaptive | 4.3122 ± 0.0180 | 3.16 | 38.91 MiB |
| Fixed | 4.2601 ± 0.0105 | 1.10 | 38.87 MiB |
| Uncompressed | 4.2444 ± 0.0167 | 1.06 | 898.49 MiB |

Each 13,045-parameter arm processed 236,016 residues in 69 optimizer updates per seed and scored the same 9,501 masked validation residues. Both compressed arms used 12,721 deep positions for 63,333 validation residues, or 4.98× compression. Adaptive routing had higher validation BPR than fixed in all three paired seeds, by 0.0370–0.0687 BPR. It also had higher mean BPR in all four length bands. The compression saved peak allocated memory in this implementation, while fixed routing was near the uncompressed training-loop time. Timings include per-update routing overhead and first-use costs, exclude validation, and use a fixed execution order on one worker. Treat the short timing differences and the 1024+ length result as exploratory. [Raw metrics](../results/protein-yeast-l4.json) · [Modal run](https://modal.com/apps/dineshdivi377/main/ap-gQ03BesXHTOJUUUMj1rHaw)

### Six-layer span-mask comparison

The 256–1024 subset of the pinned yeast audit supplied 117 training and 76 validation records. Each L4 arm ran 150 updates at batch 32 for seeds 19, 29, and 31. Within a seed, arms shared the schedule and masks. Each evaluation scored 6,339 masked positions. The test split stayed reserved. Training-loop times exclude the first two optimizer updates and validation. Peak memory is the largest allocated CUDA reading across the three seeds.

| Arm | Validation with skip, BPR ↓ | Validation without skip, BPR ↓ | Compression | Mean train seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empirical unigram | 4.16335 | 4.16335 | — | — | — |
| Adaptive | 4.16660 | 4.16475 | 4.98× | 20.99 | 826.32 |
| Fixed | 4.16675 | 4.16489 | 4.98× | 12.40 | 734.13 |
| BPE | 4.16667 | 4.16452 | 2.35× | 13.23 | 1096.14 |
| Uncompressed | 4.16693 | 4.16507 | 1.00× | 32.66 | 2417.09 |

Adaptive and fixed used identical realized positions at all recorded checkpoints. Adaptive span-length standard deviation averaged 6.89 and 7.59 residues in the two length bands. Its final paired with-skip differences against fixed were +0.00007, −0.00021, and −0.00031 BPR. The model arms all scored above the unigram mean. This experiment measures the compact yeast setting. BPE used its native realized budget, and the table compares equal updates. [Raw metrics](../results/protein-scale-v1.json) · [Modal run](https://modal.com/apps/dineshdivi377/main/ap-3lasXmMkQqUipTPrHPR2op)

### Expanded model-organism comparison

The curated UniProt `2026_04` corpus covers reviewed housekeeping proteins from baker's yeast, Arabidopsis, and C. elegans, with 753 training, 196 validation, and 148 reserved test records. The audit compared 601,156 pairs using Parasail local BLOSUM62 alignment. None of the 288,040 cross-split pairs passed the 30% identity and 80% shorter-sequence coverage thresholds. Each split contains all three organisms. [Manifest audit](../results/protein-model-organisms-audit.json)

The same 6,126,356-parameter configuration ran all four trained arms at seeds 19, 29, and 31, with 150 updates and batch size 32 on one L4. Training BPR is the online loss over updates 101–150. The unigram training score uses the same sampled masks and the validation head scores 16,138 fixed masked positions for every arm. The test split stayed reserved.

| Arm | Train BPR ↓ | Validation BPR ↓ | Validation without skip ↓ | Compression | Mean train seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empirical unigram | 4.15475 | 4.16551 | 4.16551 | — | — |
| Adaptive | 4.16537 | 4.16686 | 4.16749 | 4.98× | 22.84 |
| Fixed | 4.16578 | 4.16684 | 4.16739 | 4.98× | 13.43 |
| BPE | 4.16388 | 4.16619 | 4.16728 | 2.52× | 16.45 |
| Uncompressed | 4.16519 | 4.16700 | 4.16725 | 1.00× | 35.65 |

The paired adaptive-minus-fixed validation differences were +0.000144, +0.000044, and −0.000123 BPR. Every trained arm remained above the unigram on mean training and validation loss at the final measurement. This establishes no detectable adaptive advantage at this exposure. BPE uses its native compression. Timing excludes validation and the first two updates. [All checkpoints and seed metrics](../results/protein-model-organisms-l4.json) · [Modal run](https://modal.com/apps/dineshdivi377/main/ap-CxTkltxFCevBlIt1zjPFxf)
