# Reconstruction handoff

The masked molecular encoder–decoder, source-bundled Colab notebook, unit tests, and five-epoch CPU benchmark are ready. The CPU run passed checkpoint resumption, input-leakage, variable-batch, and router-gradient checks. See the [experiment README](mol_reconstruction/README.md) and [measured results](results/reconstruction-initial-cpu.json).

Colab browser access was denied by the saved site permission. When access is restored, run the smoke and training cells in [the notebook](Molecular_Graph_Reconstruction.ipynb) on a T4 and record GPU timing and peak memory at the matched position budget.
