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

## Integrated GPU preflight

The L40S worker passed the causal prefix and packed-molecule isolation checks with zero observed logit differences. The optimizer reload reproduced the next embedding update within the checked tolerance. Both auxiliary router losses produced finite nonzero gradients at both stages. The initial gradient norms at the intended parameters were 0.00361 and 0.00849 for co-membership, and 0.02345 and 0.00594 for connectivity. Whole-molecule contrastive loss produced a nonzero embedding gradient. Its selected weight was 0.03229, with weights of 0.05 for both router losses. Preflight peak allocation ranged from 2.76 to 3.81 GiB and estimated 702 training-loop seconds for the full comparison. [Measured preflight and all arm metrics](../results/chembl36-million-consistency.json)

## Four-arm results

Every arm completed 782 optimizer updates, saw 11,312,716 raw bytes, and used the same pass-five learned weights, inputs, and optimizer reset. Rows show the final validation checkpoint of each independently trained arm. The source was reevaluated using the continuation evaluation path. [Learning curves and readout comparison](../results/chembl36-million-consistency.png)

| Arm | Validation BPB | Compression, stages 1 and 2 | Soft co-membership MSE, stages 1 and 2 ↓ | Multiscale top-1, all / near-tie | Stage-2 completed top-1, near-tie |
| --- | ---: | --- | --- | --- | ---: |
| 1M source | 0.7247 | 2.004×, 2.930× | 0.0730, 0.1474 | 64.4%, 53.6% | 46.4% |
| Original | 0.7338 | 2.001×, 2.745× | 0.0734, 0.1506 | 66.8%, 58.0% | 42.0% |
| A · Contrastive | 0.7442 | 1.987×, 2.685× | 0.0720, 0.1491 | 69.8%, 58.9% | **50.9%** |
| B · Co-membership | 0.7355 | 1.890×, 2.884× | **0.0333, 0.1085** | 68.8%, **60.7%** | 48.2% |
| C · Connectivity | 0.7353 | 2.026×, 2.692× | 0.0761, 0.1509 | 67.3%, 57.1% | 37.5% |

Co-membership reduced soft disagreement by 55% at stage 1 and 28% at stage 2 relative to the original continuation. Hard agreement on eligible pairs also rose from 84.2% and 69.2% to 85.9% and 71.1%. Its multiscale near-tie advantage over contrastive represents two correct queries out of 112. Contrastive led on the full 202-query cohort and the completed stage-2 readout. All continuations had higher canonical validation BPB than the source. Co-membership provides evidence that the router can be supervised directly. Its advantage in molecular representations remains inconclusive.

Connectivity raised stage-2 connectedness among atom-containing chunks from 91.9% to 92.4%. The corresponding width-permutation baselines were 81.6% and 81.9%, so the gap over the matched partitions changed little. Stage-2 `[nH]` lexeme containment rose from 16/26 to 26/26, while complete `c1ccccc1` containment remained 5/22. The readout results do not show a consistent benefit from that change.

The matched multiscale BBBP AUROCs were 0.827, 0.813, 0.825, and 0.837 in arm order. FDA approval AUROCs were 0.685, 0.687, 0.668, and 0.676. Clinical toxicity AUROCs were 0.684, 0.674, 0.721, and 0.649. The ClinTox test cohorts have five and six minority labels. All results use one training seed, and the structural results use validation queries. The separate ChEMBL structural test cohort was not scored for the continued models. No low-label study was run.

| Arm | Paired training BPB | Train-loop seconds | Bytes/s after first quarter | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.9295 | 100.2 | 130,684 | 3.23 |
| A · Contrastive | 0.9433 | 84.2 | 133,937 | 3.30 |
| B · Co-membership | 0.9311 | 94.5 | 120,281 | 3.24 |
| C · Connectivity | 0.9314 | 103.7 | 109,417 | 3.20 |

The arms ran sequentially on the same worker. Timing differences can include kernel reuse and host-side supervision work. All final weights and resumable optimizer states are in the `chembl36-million-consistency-01` Volume directory. After recovery, baseline evaluation, and the continuation, workspace metered usage was $14.95, up $0.66 from the $14.29 recovery snapshot, with $0.00 billed and no live containers. Against the verified $30 credit allowance, that leaves approximately $15.05. [Completed Modal run](https://modal.com/apps/dineshdivi377/main/ap-FTqHRZhHlF0OKUsQxOVAQW)

## An aligned example

The co-membership arm produced these stage-2 chunks for two serializations of the same validation molecule. The chunk boundaries differ where each traversal places the ring and branches. [Paired examples from all arms](../results/chembl36-million-consistency.json)

```text
CO | C | (=O | ) | C(C) | S | c | 1nc(O) | c | 2 | cnn(-c3ccccc3)c | 2n | 1
O | c1c2cnn(-c3ccccc3 | ) | c | 2nc(SC(C)C(OC)=O | ) | n | 1
```
