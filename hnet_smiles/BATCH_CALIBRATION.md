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
