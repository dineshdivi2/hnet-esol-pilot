# ChEMBL 1M pretraining and hierarchical continuation

The baseline trains the existing deep learned H-Net, deep fixed H-Net, and near-matched byte Transformer from scratch at batch 512, seed 17, and the calibrated base rates of 0.0003, 0.0003, and 0.0006. All arms use the same shuffled molecule order and a linear warmup over half a pass of raw bytes. The original H-Net decoder and next-byte objective are used. The learned router keeps soft stage targets of 2× and 3×. The fixed strides are fitted to the corresponding position budgets on the training lengths.

The runner verifies the nested corpus digests, train prefix, and identical held-out splits. Each planned pass processes 55,277,691 raw bytes and 1,954 updates. It evaluates validation BPB and realized routing every pass, retains each pass's model weights and the best weights, and saves the latest optimizer state. Training-loop time includes first-pass overhead and excludes evaluation and checkpoint writes. The three L40S timeouts bound baseline compute to about $4.64 at the checked rates. [Manifest checks](../results/chembl36-nested-manifest.json) · [Modal rates](https://modal.com/pricing)

```bash
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-million-01 --million
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-million-transfer-01 --million-transfer chembl36-million-01
```

The transfer runner evaluates each arm's best validation checkpoint with the same frozen linear head budget and a fixed-width feature projection. The shared readouts are last byte, mean final state, and pooled multiscale states. The Transformer pools four depths and each H-Net pools its encoder, both hierarchy levels, and decoded output. BBBP and ClinTox splits are scaffold-disjoint and filter exact 1M training molecule identities. ChEMBL test retrieval includes alternate SMILES and same-formula, different-connectivity negatives. The test split is excluded from checkpoint selection.

## Recovered 1M results

All three arms completed five passes, 276,388,455 raw training bytes and 9,770 optimizer updates each. The recovered validation BPB and timestamps agree with the dashboard handoff. All validation minima occurred at pass five. [Raw metrics and routing summaries](../results/chembl36-million-pretraining.json) · [Training and validation curves](../results/chembl36-million-pretraining.png) · [Modal application](https://modal.com/apps/dineshdivi377/main/ap-ipPL3eNMfQWKA60ptG5KoA)

| Arm | Best validation BPB | Pass-five train BPB | Train-loop seconds | Warm bytes/s | Peak allocated GiB | Stage ratios at pass five |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Deep learned H-Net | 0.7246 | 0.6617 | 1,249.2 | 270,670 | 5.20 | 2.004×, 2.930× |
| Deep fixed H-Net | 0.7233 | 0.6472 | 1,456.0 | 226,409 | 5.32 | 1.982×, 3.026× |
| Byte Transformer | **0.7176** | 0.6542 | **1,149.8** | 243,606 | 7.91 | Uncompressed |

Warm throughput uses passes two through five and includes packing and transfers. Learned routing was 11.1% faster than the byte model in this interval, with lower peak allocation. The byte model had the lowest validation BPB and cumulative time. At the common cumulative limit of 1,149.8 seconds, completed validation checkpoints were 0.7384 at pass four, 0.7485 at pass three, and 0.7176 at pass five, respectively. Learned routing trailed fixed routing by 0.0013 BPB at equal byte exposure. These are single-seed measurements.

The 1M learned model reached 0.8539 BPB in its first pass versus 0.9279 after ten 100K passes at roughly equal byte exposure. The larger corpus and scaled warmup changed together. The 1M run's metered workspace snapshot rose from $12.02 to $14.29 with $0.00 billed. At recovery, the dashboard showed $15.71 remaining and an unchanged $0 net spend limit. [100K comparison](DEEP_COMPARISON.md)

## Frozen 1M representation baselines

The best checkpoint for each arm was pass five. The three-probe comparison used the same decontaminated splits and identical projection and head budgets. The table reports the multiscale readout for every architecture. [Full baseline probes and retrieval](../results/chembl36-million-transfer.json)

| Arm | BBBP AUROC | FDA approval AUROC | Clinical toxicity AUROC | ChEMBL structural top-1 | Near-tie top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned H-Net | 0.793 | 0.701 | 0.691 | 69.5% | 61.4% |
| Fixed H-Net | 0.848 | 0.651 | 0.779 | 68.2% | 62.1% |
| Byte Transformer | 0.809 | 0.793 | 0.780 | 67.8% | 59.8% |
| Byte histogram | | | | 68.2% | 42.4% |

The held-out structural test includes 239 queries, with 132 in the near-tie subset and about 48% uniform chance. All three multiscale vectors exceed the histogram on that subset. The differences between the learned models are small. BBBP has 161 test molecules. ClinTox has 150, with just five and six minority examples per label, so small-readout rankings are uncertain. The older 100K probes used different decontamination and splits and are unsuitable for direct score comparisons.

The continuation compares four independent objectives from the same 1M learned baseline weights. All arms use identical paired inputs. The original, whole-molecule contrastive, atom-pair consistency, and graph-connectivity variants share the causal backbone. Hard negatives are evaluation-only. [Objectives and protocol](MOLECULAR_CONSISTENCY.md)

```bash
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-million-consistency-01 --molecular-consistency
```

The transfer and consistency workers have 12- and 60-minute limits, equivalent to roughly $0.42 and $2.07 of additional compute at the checked rates. The continuation uses one worker and runs an integrated preflight before training. Volume storage is metered separately.
