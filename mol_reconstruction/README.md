# Masked molecular graph reconstruction

This experiment tests whether a single connected grouping stage can retain enough information to recover masked atoms and bond types. It compares a full atom encoder, deterministic structural grouping, and adaptive grouping. The two grouped variants use the same number of Transformer positions in each batch and can allocate different numbers to individual molecules.

The experiment uses bond-aware message passing in place of the earlier byte encoder. It reuses the public MoleculeNet sources and group definitions from `profile_entities.py`, the previous scaffold-split convention, and the hard-forward/soft-gradient idea from the byte router. Graph batching, globally deduplicated manifests, routing on observed bonds, expansion, and reconstruction metrics are new. [H-Net paper](https://arxiv.org/abs/2507.07955) · [RDKit representation and sanitization](https://www.rdkit.org/docs/RDKit_Book.html)

## Run it

Upload [the self-contained notebook](../Molecular_Graph_Reconstruction.ipynb) to Colab and select a GPU runtime for accelerator measurements. The notebook installs RDKit and SELFIES, runs the unit tests and a small reconstruction smoke run, then trains all three methods. It displays held-out molecules, groups, and completed graphs. CPU works for the same steps.

From the repo root, with PyTorch, RDKit, and SELFIES installed:

```bash
python -m unittest discover -s tests -v
python -m mol_reconstruction.train --epochs 5 --limits 256 64 64 --output reconstruction-run
```

Use `--data-dir` with locally cached MoleculeNet CSVs. `prepare_manifest` also accepts an iterable of named CSV byte strings with a `smiles` column. The defaults fetch ESOL, FreeSolv, and Lipophilicity only. Property labels are unused. The manifest stores canonical isomeric SMILES, source names and hashes, and split assignments. The graph loader materializes atom and bond features, including isotope and stereochemical annotations, and can attach ring, BRICS, and conjugated groups. Unsupported bond classes and molecules above the configurable atom limit are counted and excluded. Canonical identities are deduplicated globally. Ring-containing molecules are split by Murcko scaffold. Acyclic stereoisomers share a split group based on their achiral constitution. Similar acyclic molecules with different constitutions can still cross splits.

Every epoch saves the latest and validation-selected weights, optimizer state, and history. Re-run with the same output directory and configuration and set `--epochs` to the desired total. The metric files record time and peak allocated CUDA memory per epoch. Use one training process per run directory. In Colab, save the run archive from the Files panel or set `DRIVE_RUN_NAME` to persist checkpoints across sessions. After changing source, regenerate the notebook with `python -m mol_reconstruction.colab`.

## What the model sees

Every input has the atom count, randomized atom slots, visible atom features, observed positive bonds, and the positions of masked atoms and queried pairs. Pair queries are sampled independently of whether a bond exists. The encoder builds its groups from the observed graph only. Original SMILES, hidden features, hidden bonds, and structural annotations from the complete molecule stay outside the model. The corruption uses randomized atom order so canonical traversal cannot reveal hidden connectivity.

Two local bond-aware message-passing layers produce atom features. An observed spanning forest provides candidate merges. The structural baseline ranks them with a fixed bond-type and endpoint-degree heuristic. The adaptive router scores them from the atom embeddings and observed bond types. For a batch of \(N\) atoms, both methods accept up to \(N-\lceil rN\rceil\) merges, where \(r\) is the configured position fraction and the spanning forest limits feasible merges. The hard grouping returns exactly one group per atom, and accepted edges keep each group connected. A group-level message-passing layer uses the retained inter-group bonds, followed by a small Transformer. Expansion gathers the group embedding at each original slot and adds an identity-free slot embedding. The decoder sees those expanded embeddings and the query indices.

The supervised loss averages the cross-entropy for masked element, formal charge, aromaticity, explicit hydrogens, and the implicit-hydrogen flag, plus presence and type cross-entropy for queried bonds. Positive and no-bond queries receive equal total weight when both occur. The adaptive method adds \(\lambda[(\sum_i p_i-k)/N]^2\), where \(p_i\) is the sigmoid router score and \(k\) is the accepted merge count. Hard ranking is detached. A straight-through neighbor message proportional to \(p_i-\mathrm{stopgrad}(p_i)\) contributes zero in the forward pass and exposes a reconstruction gradient to each router score. It is a surrogate for discrete grouping. A unit test verifies nonzero router gradients with the budget term disabled.

This is **constrained masked reconstruction with known positions**. Full graph reconstruction from compressed vectors alone is untested. The evaluator combines predictions with the known parts of the input graph and checks RDKit validity and canonical constitution. Stereochemistry and isotopes are preserved in the source data and excluded from the decoder's prediction and scoring targets. Exact constitution uses a canonical comparison independent of SMILES traversal. Reconstruction quality is a separate question from performance on downstream property prediction.

## Initial CPU results

The full manifest contains 5,561 unique eligible structures across ESOL, FreeSolv, and Lipophilicity, split 4,448 / 556 / 557. The initial run used a deterministic subset of 256 / 64 / 64, seed 17, and five epochs. It resumed the one-epoch smoke checkpoints and chose epoch 5 for all three methods. All 1,485 input atom positions and both sets of 893 compressed groups passed the visible-graph connectivity check. The test masks include 403 atoms and 2,595 pair queries, 251 of them positive bonds. [Recorded metrics](../results/reconstruction-initial-cpu.json)

| Variant | Mean positions | Masked element accuracy | Bond-type accuracy | Typed positive-bond precision / recall | Valid / exact constitution | CPU training time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 23.20 | 71.0% | 62.0% | 15.1% / 63.7% | 0/64 / 0/64 | 3.09 s |
| Structural | 13.95 | 71.2% | 77.7% | 17.3% / 34.7% | 1/64 / 0/64 | 2.77 s |
| Adaptive | 13.95 | 71.2% | 72.6% | 15.0% / 39.8% | 0/64 / 0/64 | 3.01 s |

The initial raw argmax predictions produced zero valid test graphs for all three methods. An exploratory no-bond confidence threshold was then selected by typed-bond F1 on the validation split. The table uses that threshold and the recorded metrics include raw results. Always predicting carbon matches 71.2% of the masked elements, and always predicting no bond matches 90.3% of queried pairs while recovering zero typed positive bonds. The encoder compresses the graph and recovers some masked bond types. This run gives no evidence of an adaptive accuracy advantage or reliable molecular reconstruction. GPU measurements are pending.

The held-out visualizations show the original molecule, the encoder's grouping, and its masked completion. Each uses the same first three test examples. The structural visualization adds a fourth example showing its first RDKit-valid completion, which differs from the original molecule. [Uncompressed](../results/reconstruction-examples/full.png) · [Structural grouping](../results/reconstruction-examples/structural.png) · [Adaptive grouping](../results/reconstruction-examples/adaptive.png)

The next experiment is to compare stronger pair predictors or calibrators using a fresh held-out split, then check which learned grouping decisions generalize across seeds and compression budgets. Batch-level routing makes a molecule's group count depend on its batch peers. A per-molecule learned budget and a second grouping stage can use the same compressed graph interface after the current comparison is understood.
