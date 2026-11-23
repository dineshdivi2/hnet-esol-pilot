# Independent routing and SMILES serialization pilot

This experiment trains the simplified JAX byte models from initialization. Each seed pairs a learned two-stage 2×→3× model, a fixed two-stage model, and an uncompressed byte Transformer. All three use five width-32 Transformer blocks with shared initial block, embedding, and head weights within a seed. Learned routing adds two query/key router pairs and the existing rate penalty. Each seed starts with fresh model and optimizer state.

## Data and fairness

- The CPU pilot uses the same deterministically selected 768 training molecules in both conditions, all 556 validation molecules, and the original scaffold splits. The 557-member test split is held out.
- Canonical training presents one canonical isomeric SMILES per molecule and epoch. Augmented training replaces half the exposures with seeded alternative SMILES of the same molecule and verifies isomeric identity. No extra examples are added. Molecule order is paired across conditions and exact serialized input is paired across policies within each condition and seed.
- Both validation representations are fixed across all runs. The exporter records input fingerprints, raw training bytes, both BPB curves, and final metrics by atom, syntax, and functional group. Aromatic-atom and ring-label metrics score those exact target bytes. Functional group strata score the atom-lexeme bytes identified by RDKit. Strata can overlap.
- Fixed routing uses a causal prefix clock at each stage. Its two rates are calibrated to match the corresponding learned model's realized group totals on the final epoch's training strings. These rates are set before the fixed model trains. The final cut count of a validation molecule does not enter its routing. Validation rates and padded capacities are recorded for both models.
- All models use identical batch order, optimizer, width, input padding, and number of training exposures within each comparison. Byte and SMILES lengths can differ between the two data conditions. Raw bytes, realized group counts, and padded positions are separate measurements.

The runtime measures synchronized epoch time and warmed full-sequence forward latency over the same six canonical validation batches. The reported XLA memory plan covers the largest compiled training shape per run and includes inputs, outputs, temporaries, and aliases. It estimates compiled buffer demand and excludes runtime peak usage. Accelerator high-water memory is recorded only when exposed by the backend. Accelerator runs should use a fresh process for memory measurements by policy.

BPB scores exclude padding and EOS. The common training objective includes EOS. Training throughput uses raw SMILES bytes divided by the synchronized training loop duration. It excludes validation and the one-time fixed calibration.

## Run

Prepare the existing scaffold manifest using the original SMILES corpus command, then run:

```bash
python -m hnet_smiles.serialization_pilot \
  --manifest hnet-smiles-run/manifest.json \
  --output hnet-smiles-run/serialization-independent-cpu \
  --train-limit 768 --epochs 3 --width 32 --seeds 17 31 53
```

The checkpoint includes parameters, optimizer state, and epoch history. Re-run the same command after interruption to resume and reuse completed variants. Use a new output folder when changing the comparison, particularly the target epoch count, which affects the training-only calibration for fixed routing.

Original H-Net has a separate [faithful replication path](REPLICATION_NOTES.md). This pilot uses the simplified JAX model.

## Measured CPU results

All 18 runs completed with three epochs per run. Colab denied a free TPU allocation. Evaluation used the original 556 validation molecules and one identity-verified alternate SMILES for each. All 556 alternate strings differed from their canonical form.

| Training | Policy | Canonical BPB ↓ | Alternate BPB ↓ | Alternate final positions per molecule | CPU bytes/s ↑ | CPU forward ms ↓ | XLA training MiB ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Canonical | Learned | 3.8820 | 3.8645 | 9.40 | 8,131 | 24.5 | 48.78 |
| Canonical | Fixed | 3.8658 | 3.8627 | 8.69 | 7,883 | 28.2 | 46.48 |
| Canonical | Byte | 3.6906 | 3.7442 | 50.15 | 6,234 | 33.8 | 63.64 |
| Augmented | Learned | 3.9012 | 3.8314 | 9.25 | 7,353 | 35.5 | 48.78 |
| Augmented | Fixed | 3.8934 | 3.8293 | 8.93 | 7,377 | 36.4 | 46.48 |
| Augmented | Byte | 3.7418 | 3.6867 | 50.15 | 5,211 | 49.1 | 63.64 |

BPB and realized positions are means across three seeds. Throughput is the median of each seed's combined epochs two and three. Forward timing is the warmed median per 16-molecule batch. The XLA column reports a compiled training buffer estimate for the largest shape, including temporaries, arguments, and outputs minus aliases. It is distinct from measured runtime peak memory.

Augmentation lowered alternate BPB for all three policies. The augmented schedules exposed 93,320–93,375 raw bytes per seed versus 91,047 for canonical training, a difference of about 2.5%. Budgets were exactly paired across policies within each regime and seed. The fixed model's training-calibrated final totals were within 2% of learned in every seed. On alternate validation, learned routing used about 8% more final positions than fixed under canonical training and 4% more under augmented training.

Learned versus fixed alternate BPB varied in direction across seeds in both conditions. Their mean gap was about 0.002 BPB in each condition, slightly favoring fixed. For augmented training on alternate strings, learned and fixed aromatic-atom BPB was 2.928 versus 2.924, ring-label BPB was 4.897 versus 4.903, and carbonyl-atom BPB was 3.612 versus 3.627. The byte Transformer was lower on those three strata and had the best final BPB in both training conditions.

All policies first crossed an illustrative 4.0 alternate-BPB target at epoch three. In the augmented arm, their median cumulative CPU training-loop times to that checkpoint were 12.9 s learned, 12.9 s fixed, and 18.0 s byte. This is a coarse comparison at an easy common target. The byte model reached appreciably lower final BPB. Accelerator throughput, actual peak memory, and original-H-Net parity remain open.

The pilot supports a CPU tradeoff between the compressed architecture and the byte Transformer. It gives little evidence that learning the cuts adds a prediction or efficiency advantage over fixed compression at this scale.

The saved results verify equal data schedules across policies and intact causal prefixes. A separate resume smoke test reproduced the uninterrupted parameters, optimizer state, and validation metrics exactly. All 18 unit tests passed. [Measured curves, strata, calibration, and timing](../results/hnet-serialization-independent-cpu.json)
