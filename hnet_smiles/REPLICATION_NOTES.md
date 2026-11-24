# Original H-Net on SMILES bytes

[Bounded Modal L4 smoke launcher](MODAL_SMOKE.md)

This experiment uses the released 2025 H-Net at `3673fe1217ebeb0d1438c7c71d58d32bdd190ec2`. The code calls the upstream embedding, recursive encoder, routing, downsampler, main network, dechunker, residual gate, decoder and output head. The training wrapper supplies unequal-length packed molecule offsets to the upstream backbone. It implements the paper's ratio penalty on each returned router output. [Pinned upstream source](https://github.com/goombalab/hnet/tree/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2) · [Architecture and objective](https://arxiv.org/html/2507.07955v2#S2)

## Experimental differences

- The source is raw UTF-8 from canonical isomeric SMILES, with a dedicated beginning and end token. RDKit canonicalizes and assigns scaffold groups before splitting. It supplies no chunk labels or model features. Duplicate canonical structures across ESOL, FreeSolv, and Lipophilicity are grouped before splitting. Acyclic stereoisomers stay together. Similar acyclic compounds can still occur in different splits.
- Model width is 128 in the outer stages and 192 in the innermost Transformer. Block counts are reduced. The Mamba expansion is 4 to keep the packed convolution's projection stride divisible by eight at width 128. The graph and property benchmarks retain their independent inputs and objectives.
- One-stage targets are 2×, 3×, and 4×. Two-stage targets are 2× then 3× and 3× then 2×. These are loss targets. Record per-stage realized compression and the distribution of bytes and chunks per molecule. Compare the one- and two-stage variants against upstream isotropic byte Transformers at nearest parameter counts and report differences in parameters and elapsed GPU time.
- Optimize next-byte loss including end tokens, plus the original auxiliary ratio loss. Validation bits per byte are normalized by actual SMILES bytes and exclude end tokens. Choose the checkpoint on validation. Test scoring requires an explicit flag. Boundary overlays show cut locations without assigning them chemical meaning. Sampled SMILES validity and full molecular reconstruction quality are outside this initial run.

## Run and resume

Upload [the notebook](../Original_HNet_SMILES.ipynb) to Colab and select an available Ampere-or-newer GPU. The first cells prepare the corpus, followed by the pinned source and accelerator preflight. The next cell runs a one-stage smoke test, resumes its checkpoint for a second epoch, and then starts the bounded five-epoch comparison. All variants save their epoch state and validation results independently. In a retained runtime, re-run the training cell to resume. For durable checkpoints, set the optional Drive folder before the run or save the results archive while the runtime is still available. Regenerate the notebook after editing its source with `python -m hnet_smiles.colab`.

The standard FlashAttention-2 CUDA package pinned upstream requires Ampere, Ada, or Hopper hardware. The original dechunker also uses a bfloat16 Mamba scan. Colab's T4 therefore falls below this experiment's unchanged-kernel requirement. [FlashAttention-2 support](https://github.com/Dao-AILab/flash-attention#nvidia-cuda-support) · [Upstream dechunker](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/hnet/modules/dc.py)

## Verified locally

| Split | Canonical molecules | SMILES bytes before boundary tokens |
| --- | ---: | ---: |
| Training | 4,452 | 181,425 |
| Validation | 556 | 26,069 |
| Test | 557 | 22,753 |

The manifest was generated from all three existing public CSVs. Checks passed for canonical identity uniqueness, scaffold separation, packed next-byte targets and nested boundary offsets. The original router and downsampler ran in isolation on CPU, and a backward pass through the ratio loss reached the original router parameters. The training corpus is small enough for a fidelity check and a bounded comparison. It gives limited evidence about generalizing to larger molecular corpora or transferring to MAMMAL.

## Modal status

The original CUDA model passed end-to-end causal prefix, packed record isolation, language-model router gradients, and checkpoint resumption on an NVIDIA L40S. The one-stage smoke used a 2× target but realized 34.66× compression after two epochs. The subsequent two-stage run trained on the full training split and realized 2.12× then 3.06× after five epochs. Use those measured position counts to design the matched baseline comparison. [Full-dataset results](MODAL_SMOKE.md#full-dataset-two-stage-run)

## Colab status

The [uploaded notebook](https://colab.research.google.com/drive/1UP3uI7uya5o2ZeK8qx2HbTDOVjFX-3jo?authuser=1) opened successfully. The runtime picker offered a T4 and disabled L4 and A100. The attempt to run preprocessing on Colab stayed at runtime allocation. Manifest generation passed locally and in the Modal image build.
