# Controlled deep-model comparison

Phase 6 uses the frozen ChEMBL 100K dataset, batch 512, seed 17, and the original next-byte objective. The learned arm resumes Phase 5 configuration A from its pass-five model and optimizer state, including the original bytes, updates, and training-loop time. The fixed arm starts from fresh weights at the same base rate and fits causal fractional strides to the learned checkpoint's retained position counts on 2,048 seeded training molecules. The fixed policy retains the original decoder and learned boundary confidences. The byte Transformer starts fresh and tries base rates 0.0003 and 0.0006 for five passes each before continuing the trial with lower validation BPB.

Every main arm targets 20 total passes, logs validation BPB and routing distributions each pass, and writes the latest model and optimizer plus the best weights. The three workers each have a 35-minute timeout and no automatic retries. At the checked rates that bounds compute to approximately $3.61, with Volume storage metered separately. Equal exposure and equal updates coincide at this common batch size. Equal-time comparisons use completed validation checkpoints within a common cumulative training-loop budget. They include the Phase 5 training time of the learned arm's first five passes and the chosen Transformer's calibration passes. The losing Transformer trial is reported separately as tuning overhead. Time excludes evaluation and checkpoint writes, includes first-pass overhead, and can differ from whole-worker billed time.

```bash
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-deep-comparison-01 --deep-comparison
```

A separate three-pass extension is eligible only when pass 20 is the current best, both final pass-to-pass changes improve validation BPB, and the combined improvement from passes 18 to 20 is at least 0.002 BPB. Each eligible arm resumes from its pass-20 optimizer checkpoint with a 12-minute timeout. The primary comparison remains at 20 passes.

## Structure-sensitive retrieval

The validation benchmark matches an alternate SMILES to its canonical serialization in a gallery of one to four constitutional isomers. RDKit verifies that the alternatives preserve the isomeric molecule. Negatives share molecular formula and connected-component count, differ in connectivity after stripping stereochemistry, and have byte-histogram cosine of at least 0.95 with the query. Within those constraints, the nearest histogram matches are retained. A stricter reported subset requires at least one negative whose cosine is within 0.01 of the positive or exceeds it. Ties count against the positive. Top-1 chance varies with gallery size.

The frozen validation split supplies 202 queries. The byte-histogram control reaches 60.9% top-1 versus 48.8% uniform chance. In the 112-query near-tie subset it reaches 29.5% versus 48.8% chance. The subset is deliberately selected for histogram confusability, so compare models and baselines on the same queries and report both cohorts. This benchmark is distinct from the earlier 256-way retrieval experiment. No contrastive loss or chemistry-derived routing supervision is used, and this benchmark has not been used for checkpoint selection. [Validation benchmark and baseline](../results/chembl36-structure-retrieval-validation.json)

```bash
python -m hnet_smiles.structure_retrieval --manifest path/to/100k/manifest.json --output structure-retrieval-validation.json
```

## First-pass timing investigation

As a separate CPU check, shuffling and packing all 196 batches with the first two training seeds took 0.88 and 0.94 seconds on the local workstation with Torch limited to one thread. This isolates local record preparation. It does not measure CUDA transfer, compilation, synchronization, or GPU-worker contention. Phase 6 reports the first pass on each fresh worker separately so the cold overhead remains visible in cumulative comparisons.
