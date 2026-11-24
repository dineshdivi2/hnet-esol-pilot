# ChEMBL 100K equal-time comparison

The input is the ChEMBL 36 chemical-representations archive. Preprocessing uses the release's canonical SMILES field, validates and canonicalizes structures with RDKit, deduplicates canonical isomeric SMILES, and groups by Bemis–Murcko scaffold. Acyclic structures use non-isomeric canonical SMILES as their group. The parser excludes disconnected, malformed, and out-of-range strings and records the filtering counts. The retained range is 3–256 SMILES bytes. [ChEMBL 36 release](https://www.ebi.ac.uk/about/news/updates-from-data-resources/chembl-36/) · [Source archive](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_36/chembl_36_chemreps.txt.gz)

The preprocessing pipeline uses stable hash sampling across ChEMBL IDs. It assigns each scaffold group to one partition before selecting the training subset. The 100,000 training molecules are the first 100,000 entries of the ranked 1,000,000-molecule training manifest. Both manifests share the same 4,096 validation molecules and 4,096 test molecules. The training run reads only the 100K manifest and scores validation only. Raw molecular data and checkpoints stay in the Modal Volume.

The prepared manifests passed checks for exact nesting, unique canonical structures, and disjoint scaffold groups. Training contains 5,532,413 bytes in the 100K subset and 55,277,691 bytes at 1M. The median is 50 bytes per molecule in both. Before and after CPU preparation, the workspace showed $0.67 and $0.77 of metered credit usage, with $0.00 billed. [Prepared manifest metadata](../results/chembl36-nested-manifest.json) · [Modal preparation run](https://modal.com/apps/dineshdivi377/main/ap-3NnmifF9H8VxbbEEd9cZnM)

```bash
python -m modal run hnet_smiles/modal_chembl.py
python -m modal run hnet_smiles/modal_smoke.py --run-id chembl36-100k-01 --chembl
```

The three models share one L40S, one seed, batch size 32, and the same shuffled training order. The learned and fixed models use the original two-stage architecture at three times the pilot width. Their parameter counts are measured at startup. The uncompressed model uses the nearest depth at the same innermost width. The learned router uses soft 2× and 3× targets, while the fixed control calibrates position-only strides against the learned model's aggregate compression on a 2,048-molecule training sample. It retains learned confidence-based smoothing.

Each arm has a 1,200-second training-loop budget, measured with device synchronization, with validation and checkpoints every 300 seconds. A short batch window can take a run slightly past its target. Startup, evaluation, and persistence count against the shared worker timeout and are excluded from the matched training intervals. The opening 10,000-molecule throughput sample is part of the run. The CPU job is capped at 45 minutes, and the shared GPU job at 110 minutes. These resource limits size the scheduled work to fit within the $5 credit budget at the rates used for this run. [Modal pricing](https://modal.com/pricing)

## Observed results

All three arms finished on one L40S on November 24, 2026. The training loops matched within one second. Causality and packed-molecule isolation passed in every arm, and both learned routers had finite, nonzero next-byte gradients at startup. The models used the 100K manifest identified by the recorded SHA-256. The 1M corpus was prepared for future comparison. [GPU run](https://modal.com/apps/dineshdivi377/main/ap-wVIovJQZKSNnlM6lJhNae5) · [Measured results](../results/chembl36-100k-equal-time.json)

| Model | Parameters | 5 min BPB | 10 min BPB | 15 min BPB | 20 min BPB | Bytes processed by 20 min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two-stage learned H-Net | 18.23M | 1.0223 | 0.9714 | 0.9449 | 0.9292 | 35.80M |
| Two-stage fixed H-Net | 18.23M | 1.0169 | 0.9696 | 0.9463 | 0.9262 | 35.75M |
| Uncompressed byte Transformer | 16.89M | 0.9098 | 0.8872 | 0.9188 | 0.9654 | 107.44M |

Learned and fixed routing had the same capacity and processed nearly the same training bytes. Their aggregate validation positions matched within 1% at both stages. The learned model retained 118,602 then 42,154 positions, while fixed retained 118,288 then 41,884. The 0.0030 BPB difference at 20 minutes favored fixed routing for this seed.

The uncompressed baseline had 7.3% fewer parameters and sustained about 88,900 bytes/s after five minutes, versus 30,500 for learned and 29,500 for fixed H-Net. It recorded the best validation BPB within the budget at ten minutes. By 20 minutes, both H-Net arms had improved and the byte Transformer's validation BPB had risen. Training-loss curves and a held-out test comparison would be needed to assess the cause and verify the early checkpoint's advantage. The Modal Volume retains each arm's final model and optimizer state, while the results retain validation measurements from every checkpoint. The byte Transformer's ten-minute model weights were overwritten by later checkpoints.

Modal workspace usage rose from $0.67 before preparation to $3.08 after the GPU run. The GPU-job snapshots were $0.75 and $3.08. These workspace snapshots estimate the incremental credit usage. Modal showed $0.00 billed.
