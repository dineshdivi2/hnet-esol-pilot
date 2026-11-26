# Phase 7 · Frozen molecular representations

This benchmark uses only the three original ChEMBL 1M pass-five best checkpoints from `chembl36-million-01`. One L40S worker loads them sequentially in inference mode, records native-width and fixed 128-dimensional projected embeddings, and saves the three caches in the existing Modal Volume. The estimated worker compute ceiling is **$0.672** at the rates in the runner, including startup, scale-down and a short grace allowance. This estimate assumes the existing CUDA image is cached and excludes storage and transfer charges.

## Run from PowerShell

The CPU environment needs RDKit, PyTorch, NumPy, scikit-learn, and matplotlib. Modal operations also need an authenticated Modal CLI for the workspace containing `original-hnet-smiles-smoke`. The CLI is only invoked by Launch, Status, and Download. Run each command once when relevant. Status is a single read and does not start a poller.

```powershell
$artifacts = 'C:/Users/dines/Documents/AI ML projects ideas/hnet-esol-pilot/hnet-smiles-run/modal-artifacts'
./scripts/phase7.ps1 -Action Prepare -Full (Join-Path $artifacts 'chembl36-nested-v1/manifest-full.json.gz') -Classification (Join-Path $artifacts 'chembl36-million-transfer.json')
./scripts/phase7.ps1 -Action Launch
./scripts/phase7.ps1 -Action Status
./scripts/phase7.ps1 -Action Download
./scripts/phase7.ps1 -Action Evaluate
```

Prepare uses the public regression CSVs or takes `-DataDir` with local copies. All commands accept the same optional `-RunId`. A local marker prevents a second launch with the same ID. The launch log, protocol, downloaded cache and report live under `phase7-runs/<run-id>`. Status may be unavailable until the Modal worker writes its initial record. Inspect `launch.log` to distinguish startup from a failed submission.

## Protocol

- Exact pretraining overlaps are excluded. Downstream scaffold partitions are disjoint, and overlap with pretraining scaffolds is reported separately. All probes also score the scaffold-unseen portion of held-out test. The primary multiscale linear readout additionally refits at full data after excluding seen scaffolds in every split. Audit fields report unseen train, validation, and test counts, and scores with insufficient labels or classes are marked unavailable.
- The primary property experiment fits linear heads at five nested fractions under five matched seeds. The validation split picks regularization. Full-data MLPs are secondary, and native-width linear results are a sensitivity check. Both are fit locally from the retained cache.
- ChEMBL structural probes compare raw byte, native compressed and decoder states. Completed-span states read causal decoder activations at the final byte of each span. Their information access and compression accounting differ from native chunk states. The byte Transformer supplies comparable intermediate-depth pools.
- The robustness analysis scores embedding geometry, hard-negative retrieval, and property prediction changes across canonical and randomized views. Hard negatives use the existing held-out same-formula benchmark. The near-tie cohort is reported independently.
- The evaluator writes seed-level metrics, matched learned-versus-control differences and four figures covering label efficiency, structural probing, invariance, and quality versus retained positions. Seed variability covers probe and subset sampling under one pretrained checkpoint per model.
