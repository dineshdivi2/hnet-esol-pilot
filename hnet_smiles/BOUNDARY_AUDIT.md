# SMILES boundary audit

[Follow-up prediction experiment](ROUTING_EXPERIMENT.md) · [Bond-level audit](BOND_AUDIT.md)

The audit replays the previously selected Colab v5e-1 TPU checkpoints on all 556 validation molecules. It recovers each checkpoint's published validation BPB and records its hash. The byte Transformer has no chunk boundaries. The seven other configurations produce 5,560 molecule-stage records. Training and test scoring were outside this audit.

## Controls and measurements

Each control uses the same number of nonempty raw-byte chunks as the observed router on the same molecule. The evenly spaced control spreads cuts across eligible positions. The random control samples them uniformly without replacement. At stage one, any internal byte gap is eligible. At stage two, both controls sample from the observed stage-one cuts. This asks what the second stage contributes given its actual inputs. Random chunk diagnostics and motif counts are averages over 64 draws with seed 31. Expected atom-internal cuts use the exact combinatorial mean, summed over molecules.

The lexer checks that all input bytes are accounted for and distinguishes bracketed and bare atoms, bonds, branches, ring labels, and component separators. Raw spans exclude BOS. A motif is a literal, lexeme-aligned SMILES substring. Containment means that there is no cut inside it. Exact match requires the chunk to start and end at its boundaries. The literal aromatic probe uses a specific ring label and spelling, so it does not count every phenyl group. Chunk integrity is a syntax measure and does not establish graph connectivity.

## Observed results

| Learned router | Stage | Observed atom-internal cuts | Matched fixed cuts | Matched random expected |
| --- | ---: | ---: | ---: | ---: |
| 2× | 1 | 592 / 14,379 | 725 | 719.0 |
| 3× | 1 | 121 / 9,187 | 462 | 447.7 |
| 4× | 1 | 94 / 7,115 | 338 | 343.9 |
| 2×→3× | 1 | 34 / 13,466 | 632 | 612.7 |
| 2×→3× | 2 | 19 / 4,319 | 13 | 10.2 |
| 3×→2× | 1 | 344 / 9,144 | 467 | 465.9 |
| 3×→2× | 2 | 328 / 4,724 | 208 | 177.1 |

At the final 2×→3× stage, 2,730 of 3,050 chunks of 1–4 bytes contained at least one intact atom token, 307 contained only syntax, and 13 clipped an atom. Those 13 chunks differ from the 19 atom-internal cuts across all chunk lengths.

| Motif | Occurrences | 2×→3× stage 2 contained | Matched fixed contained | Matched random contained | 2×→3× stage 2 exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| `C(=O)O` | 36 | 35 | 27 | 25.5 | 0 |
| `[nH]` | 146 | 137 | 139 | 141.3 | 0 |
| `c1ccccc1` | 53 | 0 | 0 | 1.8 | 0 |
| `C(F)(F)F` | 26 | 25 | 4 | 9.1 | 0 |

## Interpretation

The 2×→3× router protects atoms strongly at stage one. Both two-stage models retained more inherited atom-internal cuts at stage two than their matched controls expected. Meanwhile, 2×→3× stage two enclosed most of the carbonyl and trifluoromethyl strings, often inside a larger chunk. It produced zero exact matches for these four probes. This is evidence of motif containment, with limited evidence of reusable motif-sized chunks. The controls measure segmentation quality. Their prediction loss was not measured.

## Reproduce

```bash
python -m hnet_smiles.boundary_audit --checkpoints PATH_TO_SWEEP \
  --manifest PATH_TO_SWEEP/manifest.json --output PATH_TO_OUTPUT
```

The output includes a JSON summary and JSONL with offsets, lengths, and substrings for each observed and matched fixed partition. The JSON also reports length distributions, exact and contained motif counts, and the most frequent observed chunks of at least five bytes across distinct molecules. The random controls are reproducible from the reported seed and the exported candidate positions.

[Measured summary](../results/hnet-boundary-audit.json) · [Full boundary export, gzipped JSONL](../results/hnet-boundaries-validation.jsonl.gz)
