# Original H-Net smoke test on Modal

The launcher uses the pinned original H-Net commit and its declared Mamba and causal-convolution sources. The CPU builder pairs PyTorch 2.6.0 CUDA 12.6 and its C++11 ABI with the checksum-pinned upstream FlashAttention wheel. It verifies FlashAttention first, checks the other compiled extensions for binary linkage, and prepares the public SMILES manifest before requesting an accelerator. The full H-Net import runs on the L4 because Mamba initializes Triton's CUDA driver at import time. A compiler wrapper targets the L4's `sm_89` and reduces compiler parallelism and log volume. The container includes `clang++` for Python's native extension linker. Kernel and model sources are used as released. [PyTorch 2.6 build notes](https://pytorch.org/blog/pytorch2-6/)

The GPU job requests one L4, caps CPU at one physical core and host RAM at 8 GiB, and sets a 15-minute function timeout and 90-second startup timeout. Application retries are zero. The CPU toolchain and extension builds have separate 10- and 20-minute timeouts and each has a two-core, 8 GiB limit. The initial rate estimate was approximately $0.23 for 15 minutes of GPU function execution and $0.05 for 20 minutes at the builder's CPU/RAM request. Base image setup, startup, storage, and provider interruptions can affect the total. Modal workspace billing controls apply separately. [Modal pricing](https://modal.com/pricing) · [Modal resource limits](https://modal.com/docs/guide/resources) · [Modal timeouts](https://modal.com/docs/guide/timeouts)

## Launch

Modal requires a valid payment method for GPU access. After adding one in the workspace and authorizing the official CLI for that workspace, run the launcher from the repo root:

```bash
python -m pip install modal==1.6.4
python -m modal setup
python -m modal run hnet_smiles/modal_smoke.py --run-id l4-smoke-01
```

The command runs one call. The Volume named `original-hnet-smiles-smoke` stores the logs, per-epoch metrics, first checkpoint and final checkpoint under the run ID. The job commits a start marker before training to prevent an automatic replay from repeating the run with the same ID. A new run ID starts a new job.

The first process runs one epoch of the 48-molecule-per-split preset. The second process loads that checkpoint and advances to epoch two. Both check causal prefix, packed-record isolation, and finite nonzero language-model gradients in the original router. Each child process has a six-minute timeout. The final metrics include validation BPB, training time, throughput, and peak allocated CUDA memory. The smoke does not start the sweep.

```bash
python -m modal volume get original-hnet-smiles-smoke l4-smoke-01 ./hnet-smiles-run/modal-l4-smoke-01
```

[Pinned upstream H-Net](https://github.com/goombalab/hnet/tree/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2) · [FlashAttention wheel and checksum](https://github.com/Dao-AILab/flash-attention/releases/expanded_assets/v2.8.0.post2) · [Modal GPU access](https://modal.com/docs/guide/gpu)
