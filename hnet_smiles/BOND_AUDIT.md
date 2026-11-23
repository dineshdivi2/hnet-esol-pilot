# Bond-level SMILES boundary audit

This evaluation compares the saved Colab TPU chunk boundaries on all 556 validation molecules. RDKit supplies bond types, graph connectivity, and structure matches. Training uses the existing unconstrained router and byte-prediction loss. RDKit annotations enter only the evaluation path.

## How the audit works

- Map complete SMILES atom lexemes to RDKit atom indices with explicit hydrogens preserved. Independently walk branch returns and ring labels to map explicit bond characters to the corresponding RDKit edges. Check that the reconstructed edge set equals RDKit's edge set for every audited molecule.
- For each real graph bond, classify its endpoint lexemes as intact in one chunk, intact in different chunks, or clipped inside at least one atom. Tabulate bond order, explicit versus implicit notation, ring closure versus traversal edge, and consecutive versus nonconsecutive atom order. Consecutive atom lexemes without a graph bond have their own denominator.
- Count cuts before, after, and inside SMILES bond symbols, branch markers, and ring labels. For directly adjacent bonded atoms, also count cuts at any gap between their complete lexemes. These syntax counts may overlap.
- Use RDKit SMARTS for carbonyl, carboxyl, nitrile, and trifluoromethyl matches. Audit aromatic atom rings with RDKit's ring sets. A structure is contained when all its complete atom lexemes are in the same chunk. A chunk may contain other atoms or syntax. Graph matches can use different SMILES spellings, so their totals can differ from the literal-string audit.
- Match cut count within each molecule and stage. The fixed control spaces cuts across available positions. The random control averages 16 uniform draws without replacement. At stage two both controls select from the observed first-stage candidates. These are descriptive comparisons of boundaries. Prediction scores for other routing policies are in the [stage-two experiment](ROUTING_EXPERIMENT.md).

## Full-validation findings

Percentages count bonds whose endpoints share one chunk and both remain intact. Denominators include bonds incident to a clipped atom. Several rows overlap.

| 2×→3× measure | Stage | Learned | Matched fixed | Matched random |
| --- | ---: | ---: | ---: | ---: |
| All graph bonds, 16,082 | 1 | 29.2% | 18.9% | 24.6% |
| Double bonds, 1,012 | 1 | 61.5% | 5.6% | 16.3% |
| Aromatic bonds, 8,364 | 1 | 8.9% | 18.8% | 22.7% |
| All graph bonds, 16,082 | 2 | 60.4% | 58.9% | 62.4% |
| Single bonds, 6,678 | 2 | 83.3% | 75.7% | 76.3% |
| Double bonds, 1,012 | 2 | 92.5% | 91.4% | 87.2% |
| Triple bonds, 28 | 2 | 100.0% | 100.0% | 100.0% |
| Aromatic bonds, 8,364 | 2 | 38.2% | 41.4% | 48.1% |
| Explicitly notated graph bonds, 1,300 | 2 | 87.9% | 84.6% | 81.8% |
| Implicitly notated graph bonds, 14,782 | 2 | 58.0% | 56.6% | 60.7% |
| Ring-closure edges, 2,036 | 2 | 9.6% | 6.2% | 10.7% |

Stage one of learned 2×→3× enclosed 377 of 379 carbonyl matches in one chunk. At that stage, the evenly spaced control contained 47 and random cuts contained about 93. Stage two enclosed 25 of 29 trifluoromethyl groups, compared with 4 for fixed and about 11 for random. The same final stage enclosed only 10 of 1,508 aromatic rings. Random stage-two selection enclosed about 79.

The learned boundaries favor some local functional groups. They leave many aromatic bonds and rings distributed across chunks. Explicit bond notation, serialization order, and the way branch and ring markers are written can contribute to these patterns. One checkpoint on canonical strings supports a descriptive finding about these boundaries. Separating notation effects from molecule-level structure requires alternate serializations or related controls.

## Checkpoint trends

A separate CPU run replayed the original training setup on 4,452 molecules. The diagnostic used a fixed sample of 64 validation molecules, with 40 carbonyl matches. Each epoch's BPB on all 556 validation molecules matched the previous CPU run exactly. The arrays in the final model and optimizer state also matched exactly.

| Epoch | Full validation BPB ↓ | Stage 1 bytes per chunk | Stage 2 bytes per chunk | Stage 1 carbonyls contained | Stage 1 matched random |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.1533 | 2.33 | 7.80 | 0 / 40 | 6.25 / 40 |
| 2 | 2.5662 | 1.68 | 4.42 | 25 / 40 | 10.50 / 40 |
| 3 | 2.2824 | 1.75 | 4.59 | 40 / 40 | 9.50 / 40 |

Stage one kept more carbonyls together after training even as its mean chunk size fell. The final two checkpoints also distinguish this effect from the total chunk count. This association does not show that protecting the carbonyls caused the BPB improvement. [Per-epoch JSON and examples](../results/hnet-bond-checkpoint-diagnostics-cpu.json)

## Reproduce

```bash
python -m hnet_smiles.bond_audit \
  --boundaries results/hnet-boundaries-validation.jsonl.gz \
  --output results/hnet-bond-boundary-audit.json
python -m hnet_smiles.tpu_train --output hnet-smiles-run/bond-diagnostic-cpu \
  --width 48 --bucket 64 --variants two_23 --epochs 3 \
  --bond-audit-every 1 --bond-audit-size 64
```

The optional training diagnostics use the same deterministically sampled validation molecules at each requested epoch and the final epoch. They reuse the full-validation BPB already calculated by the trainer. The extra forward pass is limited to the sample. Each output contains sampled BPB, realized compression, alignment counts, four matched random draws, and example chunks. Epoch reports are written individually and resumed runs use the same sample under the same configuration.

[Full-validation JSON](../results/hnet-bond-boundary-audit.json) · [OpenSMILES specification](https://opensmiles.org/opensmiles.html) · [RDKit bond representation](https://www.rdkit.org/docs/GettingStartedInPython.html)
