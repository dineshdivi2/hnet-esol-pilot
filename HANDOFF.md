# Reconstruction handoff

## Latest handoff: protein benchmark and browser-only compute (2026-12-16 IST)

**Read this before launching any new protein experiment.** The web-based ChatGPT/GitHub/Modal workflow is now operational; local Codex is optional. Unpushed local Codex commits may still exist; inspect and reconcile them before overwriting or rebasing any local work. Remote changes were merged in [PR #1](https://github.com/dineshdivi2/hnet-esol-pilot/pull/1); previous molecular and protein results were preserved.

### Scientific state

The earlier [three-organism comparison](protein_benchmark/README.md#expanded-model-organism-comparison) used 1,097 proteins, three seeds, and 150 updates per arm. All arms remained near or above unigram loss (train unigram 4.15475, validation unigram 4.16551); adaptive and fixed were nearly tied at 4.98x compression. BPE realized 2.52x, not a matched compute budget. These results do not establish that adaptive routing fails in a learnable regime.

The new [scale implementation](protein_benchmark/scale_run.py) uses Pre-LN Transformer layers, a final LayerNorm, a shared two-layer residual convolutional decoder with residue positions restored after expansion, AdamW (LR 1e-3, weight decay 0.01), gradient clipping at 1.0 and 100-update warmup followed by cosine decay. The [Modal runner](protein_benchmark/modal_scale_run.py) specifies one L40S, seed 19, batch 32, 2,000 updates per arm, validation every 500, 2,400-second worker timeout, no retries and one container. Uncompressed runs first. The synthetic CPU preflight passed on GitHub Actions, including all four arms, finite nonzero adaptive gradients, exact fixed/adaptive chunk counts and target isolation. A sandbox-local preflight was not verified; the GitHub CPU run is the actual verification.

### Observed 25K run: stopped at the scientific gate, not an infrastructure error

[GitHub run 49657587904](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49657587904) · [Modal app](https://modal.com/apps/dineshdivi377/main/ap-L9smxzLpBba8SmTsss1xb0) · code at merge commit `1ec60fd`.

- UniProt release 2026_04; 25,000 valid unique reviewed proteins of length 256–1024. Actual split: 21,253 train / 2,498 validation / 1,249 reserved test. Grouped by primary Pfam, falling back to family/accession. Exact-sequence and primary-group disjointness assertions passed; no complete homology audit.
- Cache committed to Modal Volume `hnet-protein-data`, mounted at `/data`, path `/data/swissprot-25k.tsv`. Reuse this cache.
- Validation empirical unigram: 4.18071 BPR. Uncompressed online training BPR over trailing 100 updates: 4.38883 at update 100, 4.14079 at update 500.
- Gate required train BPR strictly below 4.08071 (validation unigram minus 0.10). Observed gap to threshold: 0.06008 BPR. Gate failed intentionally, aborting before validation at update 500 and before fixed/adaptive/BPE training.
- The numerical improvement of 0.03992 against validation unigram is not a matched train comparison. No full `results/protein-scale-25k-v1.json` was produced; the logs are the primary evidence. No claim of successful contextual learning or routing superiority is justified.

**Next research decision:** first compute the empirical training unigram on the exact same sampled residues and mask schedule (especially updates 401–500). Investigate optimization/decoder behavior and whether a small controlled learnability test can separate genuine context learning from marginal amino-acid frequencies. Preserve the original gate outcome; do not silently relax the gate or rerun the identical experiment. Consider random matched-budget routing, matched compression comparisons, and structural boundary supervision only after establishing learnability. A new experiment must be explicitly requested.

### Browser-only execution contract

Security update (2026-12-16 IST): the repository owner configured a restricted Actions allowlist, read-only default workflow token permissions, external-contributor approval, and the `modal-compute` GitHub environment restricted to branch `codex/esol-pilot`. The [hardened workflow](.github/workflows/protein-scale-25k.yml) (commit `354d593`) declares that environment and restricts GPU launches to the default branch, pins all three external Actions to full commit SHAs and Modal CLI to 1.7.0, and disables credential persistence during CPU preflight. The [read-only environment authentication workflow](.github/workflows/modal-environment-auth.yml) runs without GPU or repository write permissions. The old repository-level Modal secrets must be removed after the migration check, then repeat the read-only check to rule out fallback to repository secrets. Revoke any superseded dedicated token only if unused elsewhere. Do not submit an experiment request to test authentication. Branch environment restrictions do not protect against someone who can modify trusted-branch workflows; review write access and set a Modal spending limit. No research model changes were made in this security update.

- Default branch: `codex/esol-pilot`. GitHub connector can read/write code and inspect Actions jobs/logs. Modal credentials are already securely configured as repository Actions secrets `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`; never print or request their values. [Read-only auth check](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49653317981) passed, and the actual L40S run authenticated and executed.
- [Workflow](.github/workflows/protein-scale-25k.yml) supports manual dispatch and explicit commit-triggered requests (commit `7aa2fac`). Ordinary relevant code/workflow pushes run CPU preflight only; documentation-only pushes do not match the workflow paths.
- To launch an **authorized** GPU run without manual browser clicks, create or update `.github/experiment-requests/protein-scale-25k.json` on `codex/esol-pilot` with the following schema, using a new request ID each time. This is a launch operation, not documentation:

```json
{"experiment":"protein-scale-25k","request_id":"unique-id-for-approved-run"}
```

- The workflow checks that the request file changed in the push, validates its schema, requires a successful CPU preflight, then runs the Modal command. Only one workflow in the concurrency group runs at a time. On successful training it uploads JSON and attempts a non-force commit/push to the selected branch. Result-only commits do not trigger the workflow. A scientific gate or infrastructure failure prevents the result commit; inspect the logs instead. The request file is not created by this handoff.
- [Automation CPU-only verification](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49658827411): preflight and request-detection steps passed; Modal job correctly skipped. The automatic paid-request path and successful JSON writeback are implemented but not yet observed end to end. Manual dispatch already reached GPU training. Do not submit another GPU job merely to test this plumbing.
- Run the synthetic check with `python -m protein_benchmark.scale_run --preflight`. Do not fetch UniProt or execute Modal from an unauthenticated local sandbox. Prefer GitHub Actions for execution; use Modal for GPU work. Inspect run status and logs through GitHub, and record actual measured outcomes with their commit/run IDs.

The [1M ChEMBL runs and frozen probes](hnet_smiles/MILLION_EXPERIMENTS.md) are complete. All 21 archived checkpoints and the three 9,770-update optimizer states were verified. [Phase 6B](hnet_smiles/MOLECULAR_CONSISTENCY.md) passed its GPU preflight and completed all four independent 100K paired-view continuations. Co-membership reduced cross-view router disagreement at both stages. Its representation advantage over ordinary contrastive learning remains inconclusive. Modal stores the final and resumable checkpoints. No pretraining extension or byte-model contrastive run was launched.

The [controlled deep comparison](hnet_smiles/DEEP_COMPARISON.md) finished all three 20-pass arms. Deep learned H-Net reached 0.8972 validation BPB at pass seven, versus the byte Transformer's 0.8990 at pass ten. The byte Transformer led at equal cumulative training time. Keep the pass-seven learned weights for the next fresh-data experiment. The nested manifests were reverified and provide 900,000 fresh training molecules with the same validation and test splits.

The [deep H-Net batch calibration](hnet_smiles/BATCH_CALIBRATION.md) completed all four five-pass ChEMBL arms on the L40S. Batch 512 at a base learning rate of 0.0003 gave the lowest validation BPB, 0.9066. All eight best and latest checkpoints are in the Modal Volume. The next experiment is the separately calibrated, equal-byte and equal-time comparison against deep fixed routing and the near-matched byte Transformer.

The masked molecular encoder–decoder, source-bundled Colab notebook, unit tests, and five-epoch CPU benchmark are ready. The CPU run passed checkpoint resumption, input-leakage, variable-batch, and router-gradient checks. See the [experiment README](mol_reconstruction/README.md) and [measured results](results/reconstruction-initial-cpu.json).

Colab browser access was denied by the saved site permission. When access is restored, run the smoke and training cells in [the notebook](Molecular_Graph_Reconstruction.ipynb) on a T4 and record GPU timing and peak memory at the matched position budget.

## Original H-Net SMILES replication

Colab access is restored and the original-H-Net notebook is uploaded. The current Colab account exposes a T4 with the L4 and A100 disabled. The data pipeline, upstream CPU router/downsampler checks, and notebook validation passed. The original H-Net also passed a two-epoch one-stage smoke test on Modal's NVIDIA L40S, including checkpoint resumption, causal prefix, packed isolation, and router gradients. [Fidelity notes and notebook](hnet_smiles/REPLICATION_NOTES.md) · [Measured GPU results](results/original-hnet-modal-ada-smoke.json)

## TPU SMILES chunking experiment

The [TPU protocol](hnet_smiles/TPU_NOTES.md) uses the same molecular splits with a JAX byte Transformer. The CPU and TPU smoke tests, causal prefix check, next-byte gradients at both routers, and checkpoint resume passed. Colab initially rejected a fresh TPU allocation due to its usage limit. Reattaching the earlier v5e-1 session let the smoke and all eight sweep variants finish from an uploaded copy of the notebook using the runtime terminal. [Measured results](results/hnet-smiles-tpu-v5e.json)

The checkpoint archive is `/content/hnet-smiles-tpu-results.zip` on the original notebook's active TPU runtime. The browser download was unverified, so the archive is still session-local. The tracked JSON contains the measured metrics and boundary examples. A follow-up comparison should match realized compression rates across methods and repeat across seeds.

The [boundary audit](hnet_smiles/BOUNDARY_AUDIT.md) replayed the original checkpoints, reproduced their validation BPB, and exported all 5,560 chunked molecule-stage records. It compared the observed partitions with evenly spaced and random cuts at matched per-molecule counts. The clearest atom-boundary benefit was at stage one of learned 2×→3×. Its second stage often enclosed the carbonyl and trifluoromethyl string probes, with zero exact matches for the four probes. A future modeling experiment would need matched compression and multiple seeds.

The [stage-two prediction experiment](hnet_smiles/ROUTING_EXPERIMENT.md) completed frozen exact-count interventions and 12 causal adaptation runs. Colab's TPU quota required a CPU checkpoint rerun. Learned routing improved canonical BPB over fixed and random after adaptation, with similar or worse BPB on alternate SMILES. Atom-aware routing removed atom-internal cuts and scored nearly the same as learned routing. The metrics are tracked in [the results JSON](results/hnet-stage-two-routing-cpu.json), and the checkpoints remain in the local ignored run directories.

The [bond-level audit](hnet_smiles/BOND_AUDIT.md) evaluated all 556 validation molecules from the saved TPU boundaries and tested opt-in epoch diagnostics on a three-epoch CPU replay. RDKit graph annotations are confined to evaluation. The replay reproduced the prior CPU validation curve and final checkpoint arrays exactly. Carbonyl grouping became much more frequent across the checkpoints, while whole aromatic rings rarely shared a chunk.

The [independent serialization pilot](hnet_smiles/SERIALIZATION_PILOT.md) finished all 18 CPU runs. Augmentation improved alternate-SMILES BPB across policies. Learned and fixed routing were nearly tied, and the uncompressed Transformer achieved the lowest final BPB. Both compressed variants had higher CPU throughput and lower compiled memory estimates. Colab denied a free TPU allocation; accelerator efficiency and faithful original-H-Net replication remain open.

The [full-dataset original-H-Net run](hnet_smiles/MODAL_SMOKE.md#full-dataset-two-stage-run) completed five epochs on Modal's L40S and verified next-byte gradients separately at both routers. The final validation score was 1.4112 BPB, with realized stage compression of 2.12× and 3.06×. Use the realized position counts when training the fixed-routing control. The checkpoint remains in the Modal Volume and the ignored local artifact directory.

The [seed-17 controls](hnet_smiles/MODAL_SMOKE.md#seed-17-routing-controls) completed on the L40S. Learned routing scored 1.4112 BPB against 1.4545 for fixed routing at matched aggregate positions and 1.4724 for the near-parameter-matched byte Transformer after five epochs. The uncompressed control reached 1.50 BPB in 26.18 seconds, versus 68.75 seconds for learned routing. The held-out test split remains unused. Both control checkpoints are in the Modal Volume and the ignored local artifact directory.

The [ChEMBL 100K equal-time comparison](hnet_smiles/CHEMBL_SCALE.md#observed-results) finished on a single L40S. Fixed and learned H-Net were nearly tied at 20 minutes, 0.9262 and 0.9292 validation BPB with aggregate positions matched within 1%. The uncompressed Transformer had lower validation loss at ten minutes, 0.8872, and degraded to 0.9654 at 20 minutes. The [dataset hashes and byte counts](results/chembl36-nested-manifest.json) identify the nested 100K and 1M files at `chembl36-nested-v1` in the Modal Volume. The 1M manifest has been verified and is ready for a future experiment.
