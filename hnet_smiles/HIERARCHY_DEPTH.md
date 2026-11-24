# Hierarchy readout and depth diagnostics

The diagnostic tracks use the existing ChEMBL 100K split and original CUDA kernels. Readout tests load the existing learned checkpoint. Depth profiling initializes fresh models and uses only bounded warm-up and timing steps.

## Decoder verification and frozen readouts

The audit compares the original singleton and padded forwards with packed execution on 48 validation molecules. It measures valid-byte logits, prediction agreement, and bits per byte (BPB). On 256 validation molecules, it then zeros each dechunk contribution in a separate forward pass and checks whether changing a suffix changes earlier predictions or crosses packed molecule boundaries. Zeroing the outer contribution removes both hierarchy levels' path to the output. Zeroing the inner one leaves the first compressed level's residual path available. Neither intervention updates weights.

Six frozen readouts compare the final byte with pooled encoder, decoder, compressed, and combined states. All six use the same projected width and linear-head training budget. BBBP and ClinTox use the pretraining-decontaminated scaffold splits. Additional probes predict aromatic-ring presence, multiple rings, and carbonyl presence from RDKit-derived labels on BBBP. The native LM-head test uses the difference of its `1` and `0` logit rows for a zero-shot score and as a linear-head initialization. It measures label-logit transfer without prompting or generation.

```bash
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-hierarchy-audit-01 --hierarchy-audit
```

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
