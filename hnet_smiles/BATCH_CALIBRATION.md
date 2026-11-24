# Deep H-Net batch and learning-rate calibration

Phase 5 compares four fresh initializations of the 45,691,456-parameter deep learned H-Net with the original decoder, original next-byte objective, and soft compression targets of 2× and 3×. Each arm uses seed 17, the same shuffle order per pass and the frozen 100K ChEMBL training manifest. Different batch sizes group the same ordered molecules into different numbers of optimizer updates.

| Arm | Molecules per batch | Base learning rate |
| --- | ---: | ---: |
| A | 512 | 0.0003 |
| B | 512 | 0.0006 |
| C | 1,024 | 0.0003 |
| D | 1,024 | 0.0006 |

Each arm runs up to five passes. The learning rate ramps linearly over half a training pass in raw SMILES bytes, using cumulative exposure through the current batch, then holds constant. Every group retains its original learning-rate multiplier. A worker stops before updating on nonfinite loss or gradients, or after two consecutive validation BPB scores more than 25% above the best score so far.

Each pass reports training and validation BPB, optimizer updates, training-loop wall time, bytes per second, allocated and reserved GPU memory, gradient norms, clipping, and effective stage-wise compression and boundary distributions. Training throughput includes packing and transfers and excludes the validation run, retrieval evaluation, and checkpoint writes. The worker also evaluates alternate-SMILES retrieval for six readouts on the same 256 validation molecules at every pass. Selection uses the lowest validation BPB among stable configurations that complete all five passes. The held-out test split plays no role.

```bash
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-batch-calibration-01 --calibrate-batches
```

The L40S workers write each arm's metrics, best weights, and latest optimizer checkpoint to separate directories in the existing Modal Volume. Each worker has a hard 25-minute timeout and no automatic retries. The four workers reserve one CPU and 8 GiB per instance, for a combined compute ceiling of approximately $3.44 at the checked rates. The workspace showed $20.39 in remaining credits and a $0 net spend limit at launch. [Modal pricing](https://modal.com/pricing)

## Results

All four arms completed five passes and processed 27,662,065 training bytes each. All recorded validation minima occurred at pass five. The experiment selects **A, batch 512 at 0.0003**, under this five-pass exposure. [Full metrics and checkpoint diagnostics](../results/chembl36-batch-calibration.json)

| Arm | Pass-five validation BPB | Updates | Passes 2–5 throughput | Total training-loop time | Peak allocated VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | **0.9066** | 980 | 229.8K B/s | 355.7 s | 5.22 GiB |
| B | 0.9106 | 980 | 230.5K B/s | 348.6 s | 5.16 GiB |
| C | 0.9353 | 490 | 271.7K B/s | 332.9 s | 9.55 GiB |
| D | 0.9257 | 490 | 268.6K B/s | 337.4 s | 9.62 GiB |

The batch-1,024 arms processed diverse inputs 17–18% faster across passes 2–5 than their same-rate batch-512 counterparts. Both completed with higher BPB at equal byte exposure, after half as many optimizer updates. First passes ran at 21–22K B/s. The cause of the first-pass overhead was not isolated. Full-run training times include this overhead. Time comparisons across architectures still require a sustained, near-matched byte Transformer run under the same timing protocol.

For A, realized stage compression finished at 2.03× and 2.91×. From pass one to pass five, projected alternate-SMILES top-1 retrieval fell from 47.3% to 40.2% for the byte encoder, 6.3% to 2.7% at stage 2, and 27.0% to 9.4% for multiscale pooling while validation BPB improved. An orderless byte histogram scored 62.9% on the same pairs using cosine ranking. This control uses one count per possible byte and the same tie handling as the learned readouts. These measurements describe the accessibility of molecular identity to the chosen pooling and similarity metric. They do not establish that the hierarchy erases identity information.

The Modal CLI workspace total moved from $9.71 before launch to $10.62 in the final check. Modal showed $0.00 billed. The metered delta is a workspace snapshot difference, and intermediate snapshots varied slightly. [Completed Modal run](https://modal.com/apps/dineshdivi377/main/ap-fwykrEnBPCs0DPNk9cq4lf)

Phase 6 should calibrate the byte Transformer, match the deep fixed router on realized positions using training data, and compare all three models at equal byte exposure and equal training time. The downstream readout comparison should give all backbones comparable pooling and use the shallow H-Net as a reference. These runs were outside Phase 5.
