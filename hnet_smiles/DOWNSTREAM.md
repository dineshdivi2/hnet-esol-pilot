# Downstream transfer on the ChEMBL 100K checkpoints

The comparison uses three model families and two pretraining snapshots per family. The first snapshot holds training exposure constant. The second is selected by pretraining validation BPB alone. Downstream labels and scores play no role in selecting either snapshot.

## Evaluation data

Use MoleculeNet BBBP and both ClinTox endpoints. These are the small-molecule property benchmarks studied by MAMMAL. This experiment uses its own scaffold-disjoint splits and causal-SMILES checkpoints, so its scores cannot be directly compared with the published MAMMAL results. [MAMMAL paper](https://arxiv.org/html/2410.22367) · [MoleculeNet loader documentation](https://deepchem.readthedocs.io/en/latest/api_reference/moleculenet.html)

Use isomeric canonical SMILES and count exact ChEMBL training overlaps before excluding those molecules. Keep Bemis–Murcko scaffold groups intact and assign groups to approximately 75% training, 12.5% validation, and 12.5% test while balancing endpoint classes. Treat acyclic stereoisomers as one group. Drop duplicate label conflicts per endpoint. The transfer report shows scores for the whole test split and for the subset whose scaffold was absent from ChEMBL pretraining. Some ClinTox classes contain fewer than ten held-out examples, so those results can vary substantially.

Before training any property heads, measure the consistency of base embeddings across 256 pairs of canonical and distinct randomized SMILES. Use only ChEMBL test molecules, and verify that every alternate round-trips to the exact canonical isomeric SMILES. Report paired and mismatched cosine similarity, rank-one identity retrieval, and mean reciprocal rank. Similarity is measured within each model because embedding dimensions differ across architectures.

## Protocol

Pool the final SMILES byte state. The causal model can condition this state on the full molecule string. The frozen protocol fits a linear head for 128 optimizer updates. The fine-tuning protocol resets to the original pretraining weights for each endpoint and updates the backbone and a fresh linear head for 96 steps at learning rates of 0.00002 and 0.001. Batch size is 32 and seed is 17. Every checkpoint uses the same class weights, batch schedule, and training budget for a given task. Report AUROC and average precision for each class. The locked schedules avoid selecting a downstream checkpoint using the test split.

```bash
python -m hnet_smiles.downstream prepare --chembl PATH/manifest.json --output PATH/downstream-manifest.json
python -m hnet_smiles.downstream evaluate --manifest PATH/downstream-manifest.json --checkpoints PATH/checkpoints --output PATH/downstream.json
```

The second command requires the pinned H-Net CUDA runtime. It expects `learned-a.pt`, `learned-best.pt`, `fixed-a.pt`, `fixed-best.pt`, `uncompressed-a.pt`, and `uncompressed-best.pt`. It verifies that each checkpoint used the same ChEMBL pretraining manifest. Use the optional repeatable `--checkpoint` argument to evaluate an available subset. The output saves after each completed checkpoint, and re-running skips completed checkpoints under an unchanged evaluation protocol.
