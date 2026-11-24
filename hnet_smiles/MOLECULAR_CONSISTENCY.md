# Cross-view molecular supervision for H-Net

Phase 6B starts all three continuations from the best validation checkpoint of the completed 1M learned H-Net. It resets the optimizer in each arm and uses the same 64 updates, 16 paired molecules per update, and two serialized views per molecule. Every update includes a same-formula, different-connectivity pair mined from a deterministic training-only pool. The original-objective arm receives the same two-view augmentation and hard-negative sampling as the other arms. This controls for augmentation, molecule selection, and raw bytes seen.

| Arm | Objective |
| --- | --- |
| Original | Next-byte loss and upstream soft routing budget |
| Molecular contrastive | Original loss plus final-byte symmetric InfoNCE and its same-formula restricted form |
| Hierarchy-aware | Molecular contrastive plus stage 1 and stage 2 atom-pair agreement, coherence, and completed-span structural discrimination |

The experimental coefficients are 0.05 per added term. Hierarchy-specific coefficients are averaged across both stages. The base learning rate is 0.00003 with the original stage multipliers and an eight-update linear warmup. The proposal compares a short continuation near the 1M checkpoint, with no sweep over coefficients or pooling choices.

## Correspondences and feasible intervals

RDKit explicitly permutes atom indices before writing a second isomeric SMILES. It records the serialization's RDKit output order and maps both views' complete atom lexemes to the original atom indices. Each variant must recover the same canonical isomeric identity. The model receives packed BOS and SMILES bytes. Atom spans, atom correspondences, and graphs are used to build targets and held-out diagnostics.

For atom pair (i,j), the differentiable co-membership surrogate is the product of (1-p_k) over candidate boundaries after the start of the earlier atom and through the end of the later atom's lexeme. This scores the probability that the entire interval survives without an interior boundary under the product approximation. At stage 2 the probabilities are evaluated on retained stage-1 sites, so the stage-2 term directly supervises its router conditional on the hard stage-1 decisions. The stage-1 term separately supervises the first router. The method assumes a contiguous serialization interval and never treats the hard routing decisions as differentiable.

Pairs of graph distance one or two are eligible only when the complete atoms inside both intervening intervals form connected induced subgraphs and both intervals fit within 32 bytes. A traversal may separate the same chemical motif into distant, disconnected stretches. Such intervals are excluded from this pair loss. The held-out audit reports graph-near pairs considered, eligible pairs, hard co-membership agreement, and soft MSE weighted by eligible pair count. This is a local consistency test and does not assert recovery of arbitrarily noncontiguous motifs.

## Chunk coherence and structural discrimination

At each stage, the graph-coherence term penalizes the estimated boundary mass of emitted spans whose fully covered atoms form a disconnected induced graph. It combines endpoint boundary probabilities with the probability of surviving all internal sites. The term also penalizes the probability of splitting multi-byte atom lexemes. Evaluation reports connected, disconnected, and atomless chunks, complete bonds retained, split atoms, disconnected probability mass per observed chunk, and split probability per multi-byte atom. Compression targets remain in the original objective.

The upstream deep state sampled at a chunk start is causal and cannot yet include the later bytes in that span. Structural discrimination pools byte-decoder states taken at the last byte of each completed span and performs restricted symmetric InfoNCE on these pooled vectors. These forward activations may contain information from earlier chunks. They are causal prefix readouts at span ends and do not isolate a single fragment or feed the original chunker. The conventional contrastive arm uses the same final-byte embeddings and hard-negative pool as the common contrastive term in the hierarchy arm.

## Evaluation and verification

The experiment measures full canonical validation BPB, realized compression, and sequence-only retrieval with same-formula, different-connectivity negatives. The aligned validation sample tracks graph coherence and cross-view agreement. Both sources come from the frozen holdout. The near-tie retrieval cohort deliberately challenges the byte-histogram shortcut. Retrieval is reported for final-byte and both completed-span readouts, with no retrieval outcome used for checkpoint selection.

The local verified 1M manifest produced 64 training batches of 16 paired molecules with a distinct mined pair in each batch, 112,583 raw SMILES bytes, and 59,477 eligible atom pairs. These are preprocessing observations. The focused CPU tests verify correspondence, interval probabilities, gradients to both routers through the supervision, paired-byte equality for one optimizer update, and deterministic hard-negative mining. The original CUDA runtime is needed to measure the resulting learned representations.
