# Reconstruction handoff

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
