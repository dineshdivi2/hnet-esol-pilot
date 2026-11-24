# Original H-Net smoke test on Modal

The launcher uses the pinned original H-Net commit and its declared Mamba and causal-convolution sources. The CPU builder pairs PyTorch 2.6.0 CUDA 12.6 and its C++11 ABI with the checksum-pinned upstream FlashAttention wheel. It verifies FlashAttention first, checks the other compiled extensions for binary linkage, and prepares the public SMILES manifest before requesting an accelerator. The full H-Net import runs on the L4 because Mamba initializes Triton's CUDA driver at import time. A compiler wrapper targets the L4's `sm_89` and reduces compiler parallelism and log volume. The container includes `clang++` for Python's native extension linker. Kernel and model sources are used as released. [PyTorch 2.6 build notes](https://pytorch.org/blog/pytorch2-6/)

The job prefers one L4 and can fall back to one L40S. Both are CUDA compute capability 8.9. The job caps CPU at one physical core and host RAM at 8 GiB, with a 15-minute function timeout and a 90-second container startup timeout. Application retries are zero. The CPU toolchain and extension builds have separate 10- and 20-minute timeouts and each has a two-core, 8 GiB limit. The rate estimate for 15 minutes of function execution is $0.23 on the L4 and $0.52 on the L40S. Base image setup, startup, storage, and provider interruptions can affect the total. Modal workspace billing controls apply separately. [Modal pricing](https://modal.com/pricing) · [Modal GPU fallback](https://modal.com/docs/guide/gpu#gpu-fallbacks) · [NVIDIA compute capability](https://developer.nvidia.com/cuda/gpus) · [Modal timeouts](https://modal.com/docs/guide/timeouts)

## Launch

Modal requires a valid payment method for GPU access. After adding one in the workspace and authorizing the official CLI for that workspace, run the launcher from the repo root:

```bash
python -m pip install modal==1.6.4
python -m modal setup
python -m modal run hnet_smiles/modal_smoke.py --run-id l4-smoke-example
```

The command runs one call. The Volume named `original-hnet-smiles-smoke` stores the logs, per-epoch metrics, first checkpoint and final checkpoint under the run ID. The job commits a start marker before training to prevent an automatic replay from repeating the run with the same ID. A new run ID starts a new job.

The first process runs one epoch of the 48-molecule-per-split preset. The second process loads that checkpoint and advances to epoch two. Both check causal prefix, packed-record isolation, and finite nonzero language-model gradients in the original router. Each child process has a six-minute timeout. The final metrics include validation BPB, training time, throughput, and peak allocated CUDA memory. The smoke does not start the sweep.

```bash
mkdir -p ./hnet-smiles-run/modal-artifacts
python -m modal volume get original-hnet-smiles-smoke l4-smoke-02 ./hnet-smiles-run/modal-artifacts
```

## Observed run

On November 24, 2026, the original upstream model completed both epochs on an NVIDIA L40S using PyTorch 2.6.0+cu126. It trained the 1,323,696-parameter one-stage preset on 48 molecules and evaluated 48 validation molecules. The test split was held out. A fresh process loaded model and optimizer state from epoch 1 and advanced to epoch 2. Both checkpoint files also loaded independently on CPU. The causal prefix, packed isolation, and router gradient checks passed in both processes. [Run on Modal](https://modal.com/apps/dineshdivi377/main/ap-CbONmVXjH7nfmOSSnVSPxq) · [Recorded metrics](../results/original-hnet-modal-ada-smoke.json)

| Epoch | Validation BPB | Training loop (s) | Bytes/s | Peak allocated VRAM (MiB) | SMILES bytes/chunk | Molecules with one chunk |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.4746 | 10.02 | 197.5 | 49.8 | 13.0 | 5 / 48 |
| 2 | 5.6386 | 6.54 | 302.3 | 48.0 | 34.0 | 34 / 48 |

Training-loop timings exclude container startup, the preliminary smoke checks, validation, and checkpoint I/O. The 2× target realized 13.26× and 34.66× position compression at epochs 1 and 2, respectively. At epoch 2, 70 chunks represented 2,426 input positions including beginning-of-record tokens. The jump in bytes per chunk coincided with many molecules shrinking to one chunk. This run verifies the training path and exposes a compression-budget calibration issue. It has one seed and no predictive or efficiency baseline.

The first CUDA 12.4 builds encountered a missing linker or a FlashAttention ABI mismatch. The CUDA 12.6 pair imported successfully, and moving the GPU-dependent Triton check to the worker let the image finish. An L4-only request was canceled after ten minutes without a start marker. The Ada fallback's first attempt exposed the packed Mamba stride requirement. Raising the preset's Mamba expansion from 2 to 4 kept the released kernels and resolved the alignment error. The workspace billing summary after the completed run showed $0.37 metered, $0.37 covered by credits, and $0.00 billed across the workspace.

## Full-dataset two-stage run

The `--full-two-stage` flag trains the original model jointly on 4,452 canonical training molecules and evaluates on 556 validation molecules. The run uses seed 17, batches of 16, and at most five completed epochs. Both routers choose discrete boundaries. The upstream auxiliary loss uses soft 2× and 3× targets with the same 0.03 weight used in the smoke test. Record the realized compression instead of constraining per-molecule chunk counts.

The startup check measures a next-byte-only gradient separately at each router. Each complete epoch commits model and optimizer state, validation BPB, per-stage chunk sizes, and validation boundary traces to the Modal Volume. Training stops before the two-hour function timeout when possible, leaving the last complete checkpoint. The held-out test partition is reserved for later comparisons.

```bash
python -m modal run hnet_smiles/modal_smoke.py --run-id two-stage-example --full-two-stage
```

The `two-stage-full-01` run completed all five epochs on the NVIDIA L40S on November 24, 2026. The model had 2,171,232 parameters. The next-byte-only L1 gradient norms were 3.6831 and 7.3610 for the two routers. The causal-prefix and packed-isolation checks passed, and the final model and optimizer checkpoint loaded on CPU. [Modal run](https://modal.com/apps/dineshdivi377/main/ap-C5SbVuPYykP0QTMrYFhoGR) · [Measured training and compression](../results/original-hnet-modal-two-stage.json)

| Epoch | Validation BPB | Training loop (s) | Stage 1 SMILES bytes/chunk | Stage 2 SMILES bytes/chunk | Stage 2 molecules with one retained position |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.6796 | 36.60 | 1.91 | 5.44 | 0 / 556 |
| 2 | 1.5080 | 15.92 | 2.01 | 6.17 | 0 / 556 |
| 3 | 1.4532 | 16.23 | 1.95 | 5.83 | 0 / 556 |
| 4 | 1.4171 | 15.89 | 1.94 | 5.78 | 0 / 556 |
| 5 | 1.4112 | 16.20 | 2.07 | 6.33 | 1 / 556 |

At epoch 5 the two routers retained 12,579 and 4,116 positions from 26,625 byte and beginning-of-record positions. The realized stage compression was 2.12× followed by 3.06×, or 6.47× end to end. Stage 1 retained multiple positions in every validation molecule throughout training. The training loops totaled 100.84 seconds and peaked at 90.6 MiB of allocated CUDA memory. These timings exclude startup checks, validation, and checkpoint I/O. Workspace metered usage went from $0.27 before launch to $0.51 at retrieval, with $0.00 billed in both snapshots.

The RDKit audit used all 556 validation molecules per stage and epoch. Fixed and random controls matched the number of cuts in each molecule. For stage 2, their candidate cuts were restricted to boundaries retained by stage 1. The random column averages 16 draws. [Full audit](../results/original-hnet-modal-two-stage-bond-audit.json) · [Boundary traces](../results/original-hnet-modal-two-stage-boundaries.jsonl.gz)

| Epoch 5 measure | Learned | Matched fixed | Matched random |
| --- | ---: | ---: | ---: |
| Stage 1 atom-internal cuts | 279 | 641 | 637.8 |
| Stage 2 atom-internal cuts | 33 | 80 | 79.6 |
| Stage 2 carbonyl groups contained, out of 379 | 305 | 285 | 278.6 |
| Stage 2 trifluoromethyl groups contained, out of 29 | 25 | 11 | 15.1 |
| Stage 2 aromatic rings contained, out of 1,508 | 298 | 187 | 318.1 |

Stage 2 preserved more of the tested carbonyl and trifluoromethyl groups than the matched controls. Whole-ring containment was below the matched random mean. The audit tests where boundaries fall and does not measure whether a ring's connectivity is available to the downstream network.

```bash
python -m hnet_smiles.bond_audit --boundaries results/original-hnet-modal-two-stage-boundaries.jsonl.gz --output hnet-smiles-run/two-stage-bond-audit.json
```

This run establishes that the jointly trained model can sustain distinct compression levels on this split. The validation curve comes from one initialization. A separately trained fixed-routing baseline and an uncompressed baseline are needed to attribute any prediction or efficiency advantage to learned routing.

## Seed-17 routing controls

Both controls use the same canonical scaffold split, seed 17, batches of 16, five training epochs, and an L40S. The fixed control uses the learned model's architecture and confidence-based dechunking. It replaces only the hard selection masks with a position-only schedule that restarts at each molecule, so extending a suffix cannot move earlier cuts. The fractional strides 2.121 and 3.134 were chosen using training lengths to approximate the learned keep rates. The fixed control trains with next-byte loss, leaving out the learned router's auxiliary ratio loss. The uncompressed control uses the nearest parameter count among the upstream byte Transformer configurations at width 192.

```bash
python -m modal run hnet_smiles/modal_smoke.py --run-id two-stage-controls-example --controls
```

The controls run independently from seed 17 in one container and share a 30-minute function limit. The model saves validation BPB, training time, throughput, peak allocated CUDA memory, and realized compression. The test split stays held out.

Both controls completed five epochs. All three models processed 181,425 training bytes per epoch with the same split, GPU type, and PyTorch build. The fixed and learned models had identical parameter counts. The uncompressed Transformer had 6.55% more parameters under the nearest-depth rule. The fixed schedule retained 12,566 and 4,118 validation positions, compared with 12,579 and 4,116 for learned routing. Matching aggregate positions leaves room for differences in how each router allocates chunks across molecules. [Modal control run](https://modal.com/apps/dineshdivi377/main/ap-WoUOnKaVpzp8KxEoonUMwr) · [Measured comparison](../results/original-hnet-modal-seed17-controls.json)

| Model | Best validation BPB | Training loops (s) | Median bytes/s, epochs 2–5 | Peak allocated CUDA memory (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Two-stage learned | 1.4112 | 100.84 | 11,297 | 90.6 |
| Two-stage fixed | 1.4545 | 93.13 | 12,512 | 88.8 |
| Uncompressed byte Transformer | 1.4724 | 26.18 | 34,595 | 87.3 |

At the same training-byte budget, learned routing improved BPB by 2.98% relative to fixed routing. The byte Transformer processed about 3.06× as many bytes per second in epochs 2–5 as the learned model. It reached 1.50 validation BPB after 26.18 training seconds, compared with 68.75 seconds for learned routing and 64.30 for fixed routing. Timings exclude startup, validation, and checkpoint I/O. The learned run used its own container, while the controls ran sequentially in a single container.

Both control checkpoints loaded on CPU. Workspace usage increased from $0.46 to $0.67 between the control job's billing checks, and Modal showed $0.00 billed. This is a single-seed validation comparison. A comparison at matched accelerator time can test whether the learned model still has a quality advantage when the faster byte Transformer is given more training steps.

[Pinned upstream H-Net](https://github.com/goombalab/hnet/tree/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2) · [FlashAttention wheel and checksum](https://github.com/Dao-AILab/flash-attention/releases/expanded_assets/v2.8.0.post2) · [Modal GPU access](https://modal.com/docs/guide/gpu)
