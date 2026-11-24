# ChEMBL 1M pretraining and hierarchical continuation

The baseline trains the existing deep learned H-Net, deep fixed H-Net, and near-matched byte Transformer from scratch at batch 512, seed 17, and the calibrated base rates of 0.0003, 0.0003, and 0.0006. All arms use the same shuffled molecule order and a linear warmup over half a pass of raw bytes. The original H-Net decoder and next-byte objective are used. The learned router keeps soft stage targets of 2× and 3×. The fixed strides are fitted to the corresponding position budgets on the training lengths.

The runner verifies the nested corpus digests, train prefix, and identical held-out splits. Each planned pass processes 55,277,691 raw bytes and 1,954 updates. It evaluates validation BPB and realized routing every pass, retains each pass's model weights and the best weights, and saves the latest optimizer state. Training-loop time includes first-pass overhead and excludes evaluation and checkpoint writes. The three L40S timeouts bound baseline compute to about $4.64 at the checked rates. [Manifest checks](../results/chembl36-nested-manifest.json) · [Modal rates](https://modal.com/pricing)

```bash
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-million-01 --million
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-million-transfer-01 --million-transfer chembl36-million-01
```

The transfer runner evaluates each arm's best validation checkpoint with the same frozen linear head budget and a fixed-width feature projection. The shared readouts are last byte, mean final state, and pooled multiscale states. The Transformer pools four depths and each H-Net pools its encoder, both hierarchy levels, and decoded output. BBBP and ClinTox splits are scaffold-disjoint and filter exact 1M training molecule identities. ChEMBL test retrieval includes alternate SMILES and same-formula, different-connectivity negatives. The test split is excluded from checkpoint selection.

The continuation starts from the 1M learned baseline weights and compares the original objective, a molecular contrastive control, and hierarchy-specific supervision at matched byte exposure. Probe labels and RDKit atom correspondence stay outside model inputs. The hard-negative benchmark tests structural discrimination under composition and serialization controls. [Objectives and protocol](MOLECULAR_CONSISTENCY.md)

```bash
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-million-consistency-01 --molecular-consistency
```

The transfer and consistency workers have 12- and 25-minute limits. Combined with the three baseline workers, the compute ceiling is about $5.91 at the checked rates. Volume storage is metered separately.
