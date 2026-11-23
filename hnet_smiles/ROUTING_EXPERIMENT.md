# Does stage-two routing help next-byte prediction?

[Independent training and SMILES augmentation pilot](SERIALIZATION_PILOT.md)

This experiment isolates the second stage of learned 2×→3× routing. It reuses the first-stage embedding, encoder block, and router across all comparisons. The same first-stage cuts are available to each policy. The existing default H-Net-inspired forward path is still used when no selector is supplied.

## Two comparisons

**Frozen sensitivity.** Replay the shared checkpoint and change only the stage-two selection. Fixed spaces selections evenly across incoming candidates. Random uniformly ranks incoming candidates and uses five draws. Atom-aware first ranks cuts outside atom lexemes, then ranks by the checkpoint router score. If clean cuts are insufficient, it fills from the remaining candidates to preserve the count. The experiment asserts identical realized chunk counts per molecule at both stages. Exact budget matching uses the full sequence and is an offline intervention. Its BPB is a sensitivity measurement.

**Causal adaptation.** Start each policy from the same checkpoint with fresh optimizer state. Freeze the first stage and independently adapt the remaining weights for each policy and seed. Learned and atom-aware routing use score thresholds. The atom mask reads the current input byte and prior bytes, then vetoes starts inside bracketed atoms and inside `Cl` and `Br`. Fixed uses an integer accumulator on the candidate prefix. Random uses independent uniform scores drawn without access to sequence content. The starting thresholds and final evaluation thresholds are calibrated on training molecules to the original checkpoint's realized stage-two rate. Validation final counts are checked after scoring. Causal policies have comparable aggregate budgets and can use different counts for individual molecules.

The validation readout reports byte-weighted BPB, motif and two-byte flank loss, stage-wise counts, atom-internal cuts, and warmed synchronous inference timing on six fixed batches. Byte losses exclude padding and EOS. Paired intervals resample molecules within a seed. The alternate-SMILES evaluation uses one seeded alternative per validation molecule and verifies that re-canonicalization preserves the isomeric SMILES identity. Motif byte counts can change across serializations, so compare policies within the same representation. Test molecules are held out.

## Run

```bash
python -m hnet_smiles.routing_experiment --checkpoint PATH/two_23-best.npz \
  --manifest PATH/manifest.json --output PATH/output --seeds 17 31 53 --epochs 3
```

Use `--train-limit 1024` to bound adaptation on CPU without reducing validation coverage. The script writes frozen results before training and updates the JSON after each completed seed. It also saves each adapted checkpoint.

The Colab TPU was unavailable for the measured run. A fresh CPU checkpoint was trained on the 4,452 original training molecules with three epochs and the existing width 48, batch size 16, and seed 17. CPU training padded each batch to a multiple of 64 up to the original input capacity. Adaptation used a deterministic subset of 1,024 training molecules, three epochs, and data and routing seeds 17, 31, and 53. The base checkpoint is shared across these seeds, so the experiment measures adaptation variability conditional on that pretraining run.

```bash
python -m hnet_smiles.tpu_train --output hnet-smiles-run/routing-base-cpu \
  --width 48 --bucket 64 --epochs 3 --variants two_23
python -m hnet_smiles.routing_experiment \
  --checkpoint hnet-smiles-run/routing-base-cpu/two_23-best.npz \
  --manifest hnet-smiles-run/routing-base-cpu/manifest.json \
  --output hnet-smiles-run/routing-interventions-cpu --train-limit 1024 \
  --epochs 3 --seeds 17 31 53
```

## Frozen checkpoint results

The checkpoint scored 2.28236 BPB on all 556 canonical validation molecules. The matched fixed replay scored 2.33100. Across five matched random draws, BPB ranged from 2.33659 to 2.34311. Swapping in the atom-aware replay eliminated all 25 stage-two atom-internal cuts and scored 2.28276. The per-molecule bootstrap interval for its difference from learned routing was −0.000005 to +0.000930 BPB.

The checkpoint is sensitive to wholesale changes in its learned boundaries. Avoiding the small subset of atom-internal cuts had negligible impact on this replay.

## Causal adaptation results

| Stage-two policy | Canonical BPB ↓ | Alternate BPB ↓ | Canonical chunks per molecule | Alternate chunks per molecule | CPU ms per 16-molecule batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned | 2.1986 | 2.7045 | 9.57 | 10.18 | 118 |
| Fixed | 2.2095 | 2.7015 | 9.67 | 10.17 | 79 |
| Random | 2.2158 | 2.6962 | 9.15 | 9.82 | 142 |
| Atom-aware | 2.1981 | 2.7057 | 9.71 | 10.22 | 121 |

BPB and chunk counts are means across three seeds. Timing is the median of the three warmed CPU measurements at the same padded shape. The causal comparison calibrates aggregate retention on training data. On canonical validation SMILES, the random policy retained about 4% fewer stage-two chunks per molecule than the learned policy. The fixed and atom-aware policies used about 1% more. These differences should be included when interpreting small BPB gaps.

The learned policy beat the fixed policy in canonical BPB by 0.0062–0.0167 across seeds. It also had lower canonical BPB inside the literal `C(=O)O` spans, averaging 1.875 versus 1.934 for fixed routing. The [raw results](../results/hnet-stage-two-routing-cpu.json) include the other motifs, flanks, interval estimates, cut counts, and timing. Intervals reflect paired molecule resampling within each seed, conditional on the shared CPU checkpoint.

The atom-aware policy made zero final-stage atom-internal cuts for all three seeds. Its mean canonical BPB differed from learned routing by 0.0005, and the direction varied by seed. Every policy lost roughly half a bit per byte on alternative serializations. The learned policy's canonical advantage over fixed and random routing did not carry over to the alternate strings.

The run establishes sensitivity to learned boundaries and a modest canonical prediction advantage after adaptation. Checking an accelerator speedup or robustness to different pretraining seeds would require additional experiments.
