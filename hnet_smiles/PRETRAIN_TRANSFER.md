# ChEMBL pretraining and molecular transfer

The experiment uses the verified ChEMBL 100K manifest from the equal-time comparison. It holds model sizes, seed 17, batch size 32, the optimizer settings, and the shuffled molecule order constant. Both H-Net arms have 18.23M parameters. The uncompressed Transformer has 16.89M. The fixed arm reuses fractional strides of 1.983 and 2.875 from the first experiment.

Each arm replays from initialization so that the common checkpoint contains exactly six passes. The previous H-Net checkpoints are from about 6.5 passes and the prior byte arm retained only its final weights. The runner measures training next-byte BPB, optimization loss, mean pre-clipping gradient norm, and validation BPB through pass 20. All arms evaluate at each complete pass and at half passes from 6.5 through 11.5. Each arm saves a separate common, best-validation, and latest checkpoint. The four H-Net checkpoints selected for transfer also export full traces on the ChEMBL validation split.

```bash
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-ceiling-01 --replay learned
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-ceiling-01 --replay fixed
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-ceiling-01 --replay uncompressed
```

The two H-Net workers have 90-minute limits, and the byte worker has a 45-minute limit. At the published L40S, CPU, and RAM rates, these bound pretraining-worker compute at about $7.73. The workers run concurrently with independent resources and write different files to the shared Volume. [Modal rates](https://modal.com/pricing) · [Volume behavior](https://modal.com/docs/guide/volumes)

## Pretraining results

All three arms completed 20 full passes and processed 110,648,260 training bytes each. The common pass-six checkpoints each saw exactly 33,194,478 bytes. [Recorded curves and settings](../results/chembl36-pretraining-replay.json) · [Learning-curve figure](../results/chembl36-pretraining-curves.png)

| Model | Validation BPB at pass 6 | Best validation BPB | Best pass | Validation BPB at pass 20 | Training BPB at pass 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned H-Net | 0.9380 | 0.9005 | 16 | 0.9057 | 0.7763 |
| Fixed H-Net | 0.9305 | 0.9079 | 12 | 0.9296 | 0.7410 |
| Byte Transformer | 0.8948 | 0.8786 | 10 | 0.9441 | 0.6215 |

The byte Transformer reached the lowest validation loss. Learned routing reached a modestly lower minimum than fixed routing and finished with a smaller rise in validation loss. Training loss continued to fall after the validation minimum for all three models, consistent with overfitting on this split. These are minima observed in the recorded 20-pass window for one seed.

## Molecular transfer

BBBP and both ClinTox labels come from the public MoleculeNet files. We remove molecules whose canonical identities occur in the 100K pretraining split, then create fixed scaffold-disjoint benchmark splits. The metrics also report the test subset whose scaffold group was unseen during pretraining. These are decontaminated splits for comparing the six checkpoints. IBM's MAMMAL paper used the same benchmark tasks with its own splits and a span-denoising objective. [MAMMAL paper](https://arxiv.org/html/2410.22367) · [Downstream dataset metadata](../results/chembl36-transfer-manifest.json)

The last SMILES byte provides a causal whole-molecule representation. Each checkpoint receives 128 frozen linear-probe updates and 96 end-to-end fine-tuning updates per property label. The same protocol measures representation retrieval for 256 alternate valid serializations of ChEMBL test molecules. Common pass-six checkpoints can be evaluated while pretraining continues. The second job adds the final best-validation selections to the same report. Each transfer job has a 30-minute limit, or about $1.03 in L40S, CPU, and RAM time.

```bash
python -m hnet_smiles.downstream prepare --chembl path/to/100k/manifest.json --output downstream-manifest.json
python -m modal volume put original-hnet-smiles-smoke downstream-manifest.json chembl36-transfer-v1.json
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-ceiling-01 --transfer common
python -m modal run --detach hnet_smiles/modal_smoke.py --run-id chembl36-ceiling-01 --transfer best
```

Both transfer jobs completed. At the best-validation checkpoints, the learned H-Net achieved BBBP ROC-AUC of 0.847 frozen and 0.883 fine-tuned, versus 0.822 and 0.879 for fixed H-Net and 0.840 and 0.896 for the byte Transformer. The byte Transformer had the highest best-checkpoint scores on both ClinTox labels in both evaluation modes. ClinTox test splits had only 7 and 9 minority examples, and this comparison uses one pretraining seed. [Six-checkpoint transfer report](../results/chembl36-transfer.json) · [Boundary statistics](../results/chembl36-pretraining-boundary-audit.json)

The earlier shallow-model L40S measurements include sorted and shuffled batching as well as CUDA event traces. For shuffled batches of 1,024, the measured throughputs were 496K B/s for learned H-Net, 488K B/s for fixed H-Net, and 625K B/s for the byte Transformer. [Initial profile](../results/chembl36-profiling.json) · [Extended batch profile](../results/chembl36-profiling-large-batch.json) · [Raw profiler traces](../results/chembl36-profile-traces)
