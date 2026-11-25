# Cross-view molecular supervision for H-Net

Phase 6B starts each arm from the validation-selected checkpoint of the learned 1M H-Net. Each arm sees the same 100,000 sampled training molecules in the same order, one canonical and one randomized serialization per molecule. It resets AdamW and model RNG for each arm. A single pass at up to 128 molecules per update gives 782 updates. The paired-view exposure is 11,312,716 raw bytes.

| Arm | Objective |
| --- | --- |
| Original | Next-byte loss and upstream soft routing budget |
| A · Molecular contrastive | Original loss plus final-byte symmetric in-batch InfoNCE |
| B · Atom-pair co-membership | Original loss plus soft cross-view agreement and a retention guard at both stages |
| C · Chemical connectivity | Original loss plus disconnected-span and split-atom penalties and a within-view retention guard at both stages |

The base learning rate is 0.00003 with the existing stage multipliers and 40 updates of linear warmup. Each auxiliary weight is at most 0.05 and is reduced if its starting gradient would exceed 20% of the original gradient norm. Both routing stages contribute equally to B and C. The preflight verifies gradients at the intended parameters, causal prefix and packed-neighbor isolation, finite optimizer updates, compression, and optimizer checkpoint reload. It estimates runtime before beginning the four full passes. Model and optimizer state are saved at quarter-pass intervals.

## Correspondences and feasible intervals

RDKit explicitly permutes atom indices before writing a second isomeric SMILES. It records the serialization's RDKit output order and maps both views' complete atom lexemes to the original atom indices. Each variant must recover the same canonical isomeric identity. The model receives packed BOS and SMILES bytes. Atom spans, atom correspondences, and graphs are used to build targets and held-out diagnostics.

For atom pair (i,j), the differentiable co-membership surrogate is the product of (1-p_k) over candidate boundaries after the start of the earlier atom and through the end of the later atom's lexeme. This scores the probability that the entire interval survives without an interior boundary under the product approximation. At stage 2 the probabilities are evaluated on retained stage-1 sites, so the stage-2 term directly supervises its router conditional on the hard stage-1 decisions. The stage-1 term separately supervises the first router. The method assumes a contiguous serialization interval and never treats the hard routing decisions as differentiable.

Pairs of graph distance one or two are eligible only when the complete atoms inside both intervening intervals form connected induced subgraphs and both intervals fit within 32 bytes. A traversal may separate the same chemical motif into distant, disconnected stretches. Such intervals are excluded from this pair loss. The held-out audit reports graph-near pairs considered, eligible pairs, hard co-membership agreement, and soft MSE weighted by eligible pair count. This is a local consistency test and does not assert recovery of arbitrarily noncontiguous motifs.

## Chunk coherence and structural discrimination

At each stage, the graph-coherence term penalizes the estimated boundary mass of emitted spans whose fully covered atoms form a disconnected induced graph. It combines endpoint boundary probabilities with the probability of surviving all internal sites. The term also penalizes the probability of splitting multi-byte atom lexemes. Evaluation reports connected, disconnected, and atomless chunks, complete bonds retained, split atoms, disconnected probability mass per observed chunk, and split probability per multi-byte atom. The original compression loss and a broad retention band protect against trivial all-together and all-separated assignments. A deterministic width permutation supplies the matched connectivity control.

The causal deep state at a chunk start has yet to see the later bytes of its span. For evaluation, completed-span pooling reads the original byte-decoder state at the last byte of each span. Such states may contain information from earlier chunks. They are used only for readout. Hard negatives are used only for evaluation.

## Evaluation and verification

The experiment measures full canonical validation BPB, realized compression, and sequence-only retrieval with same-formula, different-connectivity negatives. The aligned validation sample tracks graph coherence and cross-view agreement. Both sources come from the frozen holdout. The near-tie retrieval cohort deliberately challenges the byte-histogram shortcut. Retrieval is reported for final-byte and both completed-span readouts, with no retrieval outcome used for checkpoint selection.

CPU preparation produced exactly 100,000 eligible pairs of views and 4,574,910 sampled atom-pair comparisons. Fourteen sampled molecules had no usable distinct alternate view. The CPU tests verify corresponding complete atom spans, differentiable losses and intended gradients, matched input exposure, optimizer updates, retention guards, and size-matched diagnostic partitions.
