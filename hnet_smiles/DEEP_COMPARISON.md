# Controlled deep-model comparison

Phase 6 uses the frozen ChEMBL 100K dataset, batch 512, seed 17, and the original next-byte objective. The learned arm resumes Phase 5 configuration A from its pass-five model and optimizer state, including the original bytes, updates, and training-loop time. The fixed arm starts from fresh weights at the same base rate and fits causal fractional strides to the learned checkpoint's retained position counts on 2,048 seeded training molecules. The fixed policy retains the original decoder and learned boundary confidences. The byte Transformer starts fresh and tries base rates 0.0003 and 0.0006 for five passes each before continuing the trial with lower validation BPB.

Every main arm targets 20 total passes, logs validation BPB and routing distributions each pass, and writes the latest model and optimizer plus the best weights. The three workers each have a 35-minute timeout and no automatic retries. At the checked rates that bounds compute to approximately $3.61, with Volume storage metered separately. Equal exposure and equal updates coincide at this common batch size. Equal-time comparisons use completed validation checkpoints within a common cumulative training-loop budget. They include the Phase 5 training time of the learned arm's first five passes and the chosen Transformer's calibration passes. The losing Transformer trial is reported separately as tuning overhead. Time excludes evaluation and checkpoint writes, includes first-pass overhead, and can differ from whole-worker billed time.

```bash
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-deep-comparison-01 --deep-comparison
```

A separate three-pass extension is eligible only when pass 20 is the current best, both final pass-to-pass changes improve validation BPB, and the combined improvement from passes 18 to 20 is at least 0.002 BPB. Each eligible arm resumes from its pass-20 optimizer checkpoint with a 12-minute timeout. The primary comparison remains at 20 passes.

## Measured results

All arms completed 110,648,260 training bytes and 3,920 optimizer updates across 20 passes. The byte control selected a base learning rate of 0.0006. Its discarded 0.0003 calibration used 131.7 training-loop seconds. Fixed strides of 2.039 and 2.901 matched learned retained positions within 0.12% per stage on the training calibration sample. [Full training curves and timing](../results/chembl36-deep-comparison.json)

| Model | Best validation BPB | Best pass | Training BPB at best → pass 20 | Pass-20 validation BPB | Cumulative training time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deep learned H-Net | **0.8972** | 7 | 0.7702 → 0.4545 | 1.1580 | 953.6 s |
| Deep fixed H-Net | 0.9275 | 6 | 0.7897 → 0.4000 | 1.3855 | 704.5 s |
| Byte Transformer | 0.8990 | 10 | 0.7204 → 0.4646 | **1.1299** | 460.2 s |

At the common budget of 460.2 training-loop seconds, the best available checkpoints were 0.9066 for learned H-Net, 0.9275 for fixed H-Net, and 0.8990 for the byte Transformer. The learned arm includes both its 259.4-second first pass and the 257.8-second first pass on the restarted worker. Its later passes took roughly 24 seconds each, while the selected byte trial took roughly 23 seconds per pass. The byte arm ran its selected rate second on an already-used worker. These timings describe the actual runs and their startup conditions. Peak allocated VRAM across all passes was 5.22, 5.29, and 8.38 GiB, respectively.

The learned model's training BPB continued falling while validation BPB rose 29% from its minimum. This is consistent with overfitting on this split and one seed. Whether additional unique molecules reverse that trend remains open. All three validation minima predated pass 20. The comparison stopped at 20 without an extension or a 1M launch.

The final Modal CLI snapshot showed $12.05 metered versus $10.59 before launch, with $0.00 billed. The $1.46 difference is a workspace-level estimate. [Completed Modal run](https://modal.com/apps/dineshdivi377/main/ap-NaCezyGDTjeZwm97SCp7vd)

## Structure-sensitive retrieval

The validation benchmark matches an alternate SMILES to its canonical serialization in a gallery of one to four constitutional isomers. RDKit verifies that the alternatives preserve the isomeric molecule. Negatives share molecular formula and connected-component count, differ in connectivity after stripping stereochemistry, and have byte-histogram cosine of at least 0.95 with the query. Within those constraints, the nearest histogram matches are retained. A stricter reported subset requires at least one negative whose cosine is within 0.01 of the positive or exceeds it. Ties count against the positive. Top-1 chance varies with gallery size.

The frozen validation split supplies 202 queries. The byte-histogram control reaches 60.9% top-1 versus 48.8% uniform chance. In the 112-query near-tie subset it reaches 29.5% versus 48.8% chance. The subset is deliberately selected for histogram confusability, so compare models and baselines on the same queries and report both cohorts. This benchmark is distinct from the earlier 256-way retrieval experiment. No contrastive loss or chemistry-derived routing supervision is used, and this benchmark has not been used for checkpoint selection. [Validation benchmark and baseline](../results/chembl36-structure-retrieval-validation.json)

```bash
python -m hnet_smiles.structure_retrieval --manifest path/to/100k/manifest.json --output structure-retrieval-validation.json
```

## First-pass timing investigation

As a separate CPU check, shuffling and packing all 196 batches with the first two training seeds took 0.88 and 0.94 seconds on the local workstation with Torch limited to one thread. This isolates local record preparation. It does not measure CUDA transfer, compilation, synchronization, or GPU-worker contention. Phase 6 reports the first pass on each fresh worker separately so the cold overhead remains visible in cumulative comparisons.

## Preparing the nested 1M comparison

The two local manifest files match the published SHA-256 checksums. The 100K train split is the exact prefix of the 1M train split. The remaining 900,000 training molecules contain 49,745,278 SMILES bytes. The 4,096 validation and 4,096 test records are identical between manifests. Canonical identities and scaffold groups are disjoint across splits. [Manifest verification metadata](../results/chembl36-nested-manifest.json)

A fresh-data continuation should start both arms from the best learned 100K weights. Use the same optimizer reset, learning-rate schedule, and exposure checkpoints for the fresh-data arm and an arm that replays the original 100K. The best checkpoint stores model weights, and the run retains optimizer state at the latest pass. This design isolates the response to fresh molecules from the response to an optimizer reset or simply taking more steps. Keep validation fixed and report the small difference in bytes per update if the two molecule pools differ. A separate 1M from-scratch comparison can then estimate equal-exposure and equal-time scaling against the byte model on the same split.
