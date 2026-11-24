# Hierarchy readout and depth diagnostics

The diagnostic tracks use the existing ChEMBL 100K split and original CUDA kernels. Readout tests load the existing learned checkpoint. Depth profiling initializes fresh models and uses only bounded warm-up and timing steps.

## Decoder verification and frozen readouts

The audit compares the original singleton and padded forwards with packed execution on 48 validation molecules. It measures valid-byte logits, prediction agreement, and bits per byte (BPB). On 256 validation molecules, it then zeros each dechunk contribution in a separate forward pass and checks whether changing a suffix changes earlier predictions or crosses packed molecule boundaries. Zeroing the outer contribution removes both hierarchy levels' path to the output. Zeroing the inner one leaves the first compressed level's residual path available. Neither intervention updates weights.

Six frozen readouts compare the final byte with pooled encoder, decoder, compressed, and combined states. All six use the same projected width and linear-head training budget. BBBP and ClinTox use the pretraining-decontaminated scaffold splits. Additional probes predict aromatic-ring presence, multiple rings, and carbonyl presence from RDKit-derived labels on BBBP. The native LM-head test uses the difference of its `1` and `0` logit rows for a zero-shot score and as a linear-head initialization. It measures label-logit transfer without prompting or generation.

```bash
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-hierarchy-audit-01 --hierarchy-audit
```

On the pass-16 learned checkpoint, native singleton and right-padded next-byte predictions agreed with packed execution on 99.96% and 100% of 2,811 valid bytes, respectively. Both absolute BPB differences were below 0.00012. The sampled suffix and packed-neighbor perturbation checks had zero logit differences. The original decoder was preserved. [Decoder audit](../results/chembl36-decoder-audit.json)

| Decoder intervention | Validation BPB | Ring-notation bits per byte |
| --- | ---: | ---: |
| Intact | 0.869 | 0.689 |
| Inner dechunk contribution zeroed | 0.949 | 0.996 |
| Outer dechunk contribution zeroed | 1.982 | 5.007 |

The inner ablation shows that the pretrained decoder uses the deepest compressed level, especially for ring notation. The outer ablation removes the joint hierarchy signal and cannot isolate the first level's independent contribution. These are frozen-checkpoint interventions on a validation sample of 256 molecules. [Full per-byte breakdown](../results/chembl36-decoder-audit.json)

| Frozen readout | BBBP AUROC | FDA approval AUROC | Clinical toxicity AUROC | Alternate-SMILES top-1 retrieval |
| --- | ---: | ---: | ---: | ---: |
| Final byte | 0.815 | 0.763 | 0.724 | 2.7% |
| Mean decoder | 0.808 | 0.896 | 0.799 | 16.0% |
| Mean byte encoder | 0.855 | 0.879 | 0.806 | 60.5% |
| Mean stage 1 | 0.867 | 0.760 | 0.688 | 10.9% |
| Mean stage 2 | 0.772 | 0.696 | 0.598 | 5.9% |
| Multiscale mean | 0.880 | 0.884 | 0.784 | 25.8% |

The multiscale probe gave the best BBBP AUROC. Mean byte-encoder states gave the strongest alternate-SMILES retrieval across 256 matched pairs. They also gave the best aromatic-ring and carbonyl probe AUROCs at 0.999 and 0.968, while the mean decoder scored 0.999 on the multiple-ring probe. The stage-2 mean scored 0.890, 0.736, and 0.983 on those three structural tasks, respectively. These labels can correlate with visible SMILES syntax, so probe accuracy measures label recoverability from the states. It does not establish graph invariance or explain how the model stores connectivity.

The zero-shot LM-head test scored 0.515–0.533 AUROC. Native-row initialization underperformed random initialization in all three matched linear-head comparisons. The frozen probes use one checkpoint, one seed, and one scaffold split per dataset. BBBP has 226 test molecules and each ClinTox label has only 7 or 9 minority examples among 174 test molecules. The highest score in this table can vary with the probe seed and split. [Frozen readouts and LM-head report](../results/chembl36-hierarchical-probe.json)

## Depth and batch profiling

| Model | Layout | CPU parameter budget |
| --- | --- | ---: |
| Shallow H-Net | `["m1", ["T1m1", ["T2"], "m1T1"], "m1"]` | 18,226,208 |
| Inner-only T8 | `["m1", ["T1m1", ["T8"], "m1T1"], "m1"]` | 38,139,680 |
| Proposed deeper H-Net | `["m2", ["T1m2", ["T8"], "m2T1"], "m2"]` | 45,691,456 |
| Near-matched byte Transformer | `["T12"]` | 45,433,152 |

The byte control has the same width as the innermost H-Net level and a feed-forward width of 1,408. Its parameter count is 0.57% below the proposed H-Net. Changing only the innermost stack in the intermediate model isolates the depth change from the additional outer Mamba blocks for throughput measurements. The H-Net controls use the original soft 2× and 3× ratio targets.

```bash
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-deep-profile-01 --depth-profile
```

The worker verifies the analytical counts by instantiating each model on CPU, then profiles four models at batches 256, 512, and 1024 using identical shuffled prepacked ChEMBL inputs. Each case warms for two passes over its sample and measures three passes. Measurements include forward, backward, and optimizer timings and peak allocated and reserved CUDA memory. The 15-minute worker is bounded to approximately $0.52 of L40S, CPU, and RAM compute at published rates. [Modal rates](https://modal.com/pricing)

| Model | Batch 256, K B/s | Batch 512, K B/s | Batch 1024, K B/s | Batch 1024 allocated / reserved GiB |
| --- | ---: | ---: | ---: | ---: |
| Shallow H-Net | 43.1 | 420.6 | 575.9 | 4.90 / 7.21 |
| Inner-only T8 | 53.5 | 148.3 | 205.1 | 5.81 / 7.98 |
| Proposed deeper H-Net | 39.5 | 225.8 | 316.4 | 7.53 / 8.29 |
| Near-matched byte Transformer | 229.6 | 250.2 | 248.3 | 14.02 / 14.75 |

All 12 cases completed on one L40S, and model instantiation confirmed all four parameter counts. At batch 1,024, the proposed H-Net processed 27.4% more bytes per second than the near-matched Transformer, with 46.3% less peak allocated VRAM. At batch 512 the Transformer was faster. The shallow H-Net was faster than both on the batch-1,024 workload, with roughly 40% of the deeper model's parameters. [Measured profile and step timings](../results/chembl36-depth-profile.json)

Each depth row measures 3,072 molecule presentations over the same 1,024 sampled molecules. The batch-1,024 rows have three timed steps each. Several batch-256 H-Net steps took multiple seconds after warm-up, and the inner-only T8 row had slower outliers at all three sizes. Reported throughput keeps those steps. The cause of the stalls was not isolated. Realized compression was not logged in this short profile, so the timing comparison across layouts cannot separate routing behavior from depth. It also excludes preprocessing and device transfer from throughput and has no convergence or time-to-quality measurements.

Batch 1,024 is the best measured candidate for the full proposed layout. Learning-rate and warm-up calibration should compare it with batch 512 at matched byte exposure and record optimizer updates, realized compression, and validation BPB against accelerator time. No backbone pretraining or large-batch calibration was launched in these phases.

## Modal cost

The workspace billing snapshots on November 25, 2026 showed $9.36 metered before the runs and $9.85 afterward, a $0.49 increase. Credits covered the metered total and billed cost was $0.00 in both snapshots. These are workspace totals at the time of the checks.
