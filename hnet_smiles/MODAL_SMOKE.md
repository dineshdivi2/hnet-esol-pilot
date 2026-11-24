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

[Pinned upstream H-Net](https://github.com/goombalab/hnet/tree/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2) · [FlashAttention wheel and checksum](https://github.com/Dao-AILab/flash-attention/releases/expanded_assets/v2.8.0.post2) · [Modal GPU access](https://modal.com/docs/guide/gpu)
