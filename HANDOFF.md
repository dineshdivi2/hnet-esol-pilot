# Reconstruction handoff

The masked molecular encoder–decoder, source-bundled Colab notebook, unit tests, and five-epoch CPU benchmark are ready. The CPU run passed checkpoint resumption, input-leakage, variable-batch, and router-gradient checks. See the [experiment README](mol_reconstruction/README.md) and [measured results](results/reconstruction-initial-cpu.json).

Colab browser access was denied by the saved site permission. When access is restored, run the smoke and training cells in [the notebook](Molecular_Graph_Reconstruction.ipynb) on a T4 and record GPU timing and peak memory at the matched position budget.

## Original H-Net SMILES replication

Colab access is restored and the original-H-Net notebook is uploaded. The current Colab account exposes a T4 with the L4 and A100 disabled. The data pipeline, upstream CPU router/downsampler checks, and notebook validation passed. Resume the GPU experiment when an Ampere-or-newer runtime is available. Start with the one-stage smoke and resume check before running the configured ratios. [Fidelity notes and notebook](hnet_smiles/REPLICATION_NOTES.md)
