# Learned SMILES chunking on TPU

[Full-validation boundary audit](BOUNDARY_AUDIT.md)

This JAX experiment tests causal learned chunking on the scaffold splits used by the original H-Net SMILES experiment. It uses lightweight Transformer blocks and omits the upstream Mamba and FlashAttention kernels. It does not modify MAMMAL.

## Model and comparison

All variants use five causal Transformer blocks of equal width. The byte control runs all five at byte resolution. A model with one stage places one block on each side of the bottleneck and runs three at chunk resolution. A model with two stages places a block before each router and after each expansion, with one block at the deepest resolution. The fixed controls start a chunk every two positions or every two then three positions. Learned variants test 2×, 3×, 4×, 2×→3× and 3×→2× target ratios.

At each layer, the cosine distance between learned projections of adjacent states gives a boundary probability p = (1 − cos(q_prev, k_current)) / 2. A threshold of 0.5 selects starts. Position zero is always kept. A chunk represents the causal state at its start, and expansion returns the most recent available chunk state to each position. It cannot see later bytes. The decoder also receives the local residual, so this is a next-byte experiment with a hierarchy and a skip connection, not a standalone compression codec.

The loss is mean next-token cross-entropy plus a weighted sum of squared deviations from each stage's target boundary rate. The expanded context is multiplied by a factor whose value is 1 and whose gradient is the derivative of p on eligible positions. The budget term uses the kept boundary rate forward and differentiates through the mean probability. This sends gradient through hard routing while keeping the forward decisions discrete.

Each stage has a static capacity of ceil(1.5 × padded input length / target ratio), capped at the input length. When a sequence fills the buffer, later proposals reuse the last slot. Offsets, overflow, and true group counts report what the model actually did. TPU wall time depends on allocated tensor shapes as well as the number of used chunks. Dense padding and local blocks can dominate runtime at this scale.

## Run

Open [HNet_SMILES_TPU.ipynb](../HNet_SMILES_TPU.ipynb) in Colab, select **Runtime → Change runtime type → v5e-1 TPU**, and run in order. The smoke cell checks causal isolation and language-model gradients at both routers. It also resumes a checkpoint across separate processes. The sweep uses all training and validation molecules and three epochs per variant. See [the Drive notebook](https://colab.research.google.com/drive/1K1LhxOYox8gWW3VwtYAsJ2y7iDyaTt-t?authuser=1).

For a local CPU test, install JAX, Optax, PyTorch, RDKit, and SELFIES in your experiment environment, then run:

```bash
python -m hnet_smiles.tpu_train --output hnet-smiles-run/tpu-smoke --check \
  --limit 48 --width 32 --batch-size 8 --epochs 1 --variants byte one_2 two_23
```

Re-run with the same output and settings and a larger `--epochs` value to resume. Notebook checkpoints are ephemeral by default. Copy them from the Files panel or set `RUNS` to a folder under a mounted Drive before training. Regenerate the notebook with `python -m hnet_smiles.tpu_colab`.

## Read the outputs

Validation bits per byte exclude EOS, padding, and the BOS input. The results include stage-local input positions per chunk and original SMILES bytes per chunk for every stage. Counting starts includes the mandatory BOS position, so a BOS-only chunk has zero raw bytes. The per-molecule group counts and raw-byte span percentiles show variation that the mean hides. Example offsets are in model positions, where zero is BOS, and the notebook renders them against the original SMILES.

The comparison matches Transformer depth and width. Learned variants add router parameters. Nominal ratios can produce different measured compression rates. A comparison at matched realized rates and multiple seeds is needed before drawing conclusions about quality or efficiency. The validation split is used for checkpoint selection. Reserve `--test` for a frozen comparison.

## Colab v5e-1 results

The run completed with JAX 0.11.2, seed 17, width 48, batch size 16, and three epochs per variant. It used 4,452 training molecules and 556 validation molecules. The 557 test molecules were held out. The corpus fingerprint matched the original SMILES experiment. [Raw metrics, epoch times, and example boundaries](../results/hnet-smiles-tpu-v5e.json)

| Variant | Validation bits per byte ↓ | Stage 1 raw bytes per chunk | Stage 2 raw bytes per chunk |
| --- | ---: | ---: | ---: |
| Byte Transformer | 2.1376 | — | — |
| Fixed 2× | 2.2315 | 1.94 | — |
| Learned 2× | 2.2267 | 1.75 | — |
| Learned 3× | 2.2450 | 2.67 | — |
| Learned 4× | 2.2460 | 3.39 | — |
| Fixed 2×→3× | 2.2910 | 1.94 | 5.58 |
| Learned 2×→3× | 2.2695 | 1.86 | 5.35 |
| Learned 3×→2× | 2.3059 | 2.68 | 4.93 |

For learned 2×→3×, the 10th, 50th, and 90th percentiles were 14, 25, and 35 groups per molecule in stage one and 4, 9, and 14 in stage two. Stage two averaged 2.88 incoming stage-one positions per group. No boundary proposals overflowed the buffers on validation.

The byte Transformer scored best. Learned 2×→3× had lower validation loss than its nominal fixed control, with less realized compression. Epoch-one timings include JIT compilation, and later epochs are too short for a reliable speed comparison from this run alone.

The TPU smoke test verified that changing future input bytes did not change earlier logits. Next-byte gradient norms were 0.04567 and 0.04681 at the two routers with the budget loss off. The two-stage smoke run resumed in a fresh process and completed epoch two.
