# H-Net Dynamic Chunking for MAMMAL-Style Biomedical Models

ML researcher review of hnet-esol-pilot, 1D representation analysis, and forward experiment roadmap (SMILES & standalone proteins) — December 2, 2026.

> Source: user-supplied HNet_MAMMAL_Research_Review_and_Roadmap.docx. This Markdown rendering preserves the review's substantive content for repository readers and coding agents. It is an external review and proposed roadmap, not a new experiment result. See the repository experiment records for authoritative measurements.

## Executive verdict

The hnet-esol-pilot repository is unusually disciplined, scientifically honest empirical ML research, especially for a budget-constrained project (~$15 metered compute across the work through the 45.7M-parameter 1M ChEMBL runs). It demonstrates experimental hygiene: Murcko scaffold splits, decontamination, matched realized compression, byte-histogram controls, and preflight gradient/causal checks. It currently stands as a strong diagnostic/negative-result pilot rather than a publication-ready win. On short (~55-byte) SMILES, causal 1D dynamic chunking achieved ~5.9× compression and 34% lower VRAM than the byte Transformer, but did not yet beat blind fixed chunking or an uncompressed byte Transformer on accuracy or beat the byte Transformer on cumulative training time. To test the core “New York” non-uniform chunking hypothesis against MAMMAL, the highest-leverage next steps are (1) bidirectional span-pooled MLM with a global adaptive budget, (2) long 1D-contiguous protein sequences (256–1,024+ residues) and protein+SMILES pairs, and (3) SAFE (fragment-contiguous SMILES) plus bond-type auxiliary supervision.

## 1. Review of current SMILES work

The repository progressed from an initial ESOL pilot to a 144-job MoleculeNet sweep, a masked graph reconstruction prototype, TPU JAX runs, a 100K deep comparison, a 45.7M-parameter 1M ChEMBL three-arm pretraining benchmark, and Phase 6B cross-view router supervision ([HANDOFF.md](HANDOFF.md), [MILLION_EXPERIMENTS.md](hnet_smiles/MILLION_EXPERIMENTS.md)).

| Experiment track | Key measured results | Main takeaway |
| --- | --- | --- |
| ESOL pilot & 144-job T4 sweep ([README](README.md)) | Learned two-stage (~3.83 B/chunk) beat fixed two-stage in 3/36 validation and 5/36 test comparisons across ESOL, FreeSolv, Lipophilicity. | No general sample-efficiency advantage on short supervised SMILES/SELFIES. |
| Structural entity profiling ([README](README.md)) | Conjugated groups span 15–51 bytes (p50/p90) and are non-consecutive in SMILES atom order 35–56% of the time; learned stage 2 enclosed 6/122 groups. | Mechanistic explanation for why 1D contiguous byte cuts struggle on standard SMILES. |
| 1M ChEMBL pretraining (45.7M parameters, L40S) ([results](hnet_smiles/MILLION_EXPERIMENTS.md)) | Validation BPB: byte Transformer 0.7176 (1,149.8 s, 7.91 GiB); fixed H-Net 0.7233 (1,456.0 s, 5.32 GiB); learned H-Net 0.7246 (1,249.2 s, 5.20 GiB, ~5.87× compression). | Learned H-Net cut VRAM by 34% and ran 11.1% faster in warm bytes/s, but trailed the byte model on BPB and cumulative training time. |
| 1M frozen transfer probes ([results](hnet_smiles/MILLION_EXPERIMENTS.md)) | BBBP/FDA/ClinTox AUROC: byte 0.809/0.793/0.780; fixed 0.848/0.651/0.779; learned 0.793/0.701/0.691. Near-tie isomer top-1 ~60–62% vs. 42.4% histogram. | All learned models beat the byte-histogram shortcut on near-tie retrieval, but BBBP (161) and ClinTox (150, 5–6 minority examples) are too small to rank backbones confidently. |
| Phase 6B cross-view supervision ([results](hnet_smiles/MOLECULAR_CONSISTENCY.md)) | Co-membership cut soft cross-view disagreement by 55% (stage 1) and 28% (stage 2); near-tie retrieval 60.7% vs. 58.9% contrastive (+2/112 queries). Complete c1ccccc1 stayed 5/22. | Router is steerable, but downstream representation gain remains inconclusive. |

### What can vs. cannot be inferred from current SMILES chunking

- **Information retention — partially yes, with caveat:** Compressing SMILES ~5.9× stayed within 0.0070 BPB of the uncompressed byte Transformer (0.7246 vs. 0.7176). However, because upstream H-Net includes a local residual skip connection directly to the byte decoder ([TPU_NOTES.md](hnet_smiles/TPU_NOTES.md)), low next-byte BPB does not prove the compressed chunks alone retain full molecular structure.
- **Better chemical representation — not yet supported:** Learned H-Net did not establish superiority over fixed H-Net or the uncompressed byte Transformer on downstream property probes or the 144-job sweep; the major comparisons are single-seed (seed 17).
- **Relation retention (bonds, rings, connectivity) — mixed/bottlenecked:** Models beat the orderless byte-histogram baseline on constitutional-isomer retrieval (~60–62% vs. 42.4%), demonstrating sensitivity beyond the histogram. Yet whole aromatic rings rarely shared a chunk (5/22 in Phase 6B), and in Phase 5 batch calibration ([BATCH_CALIBRATION.md](hnet_smiles/BATCH_CALIBRATION.md)), stage-2 alternate-SMILES retrieval dropped from 6.3% to 2.7% as LM BPB improved, suggesting the causal objective may favor traversal order over molecular identity.

### Key gaps before making strong claims

- Missing static subword baseline (BPE / SMILES Pair Encoding): the review proposes static SPE/BPE at ~4–6 bytes/token before training, without router/dechunker overhead. Test dynamic chunking against static BPE at matched compression.
- Short sequence regime: at ~55 bytes average on ChEMBL, attention can be small relative to outer encoder, router, and dechunker overhead.
- Single seed and tiny downstream splits: core comparisons need three seeds and larger downstream benchmarks (e.g. TDC ADMET or ProteinGym/FLIP) plus simple anchors (e.g. ECFP4 + GBDT).

## 2. MAMMAL alignment and better 1D representations for H-Net

The review describes IBM's MAMMAL ([arXiv:2410.22367v3](https://arxiv.org/abs/2410.22367v3)) as a 458M-parameter 1D sequence-based multimodal foundation model combining encoder-only and encoder-decoder modes via a modular tokenizer. Its protein/antibody inputs are amino-acid sequences rather than 3D structures, alongside SMILES and gene IDs plus continuous expression scalars.

The motivating hypothesis is to replace rigid modality-specific tokenization with a learned content-adaptive patchifier. The “New York” multistage analogy depends on contiguity of higher-level units in the input representation and sufficient sequence length. Sequence encodings preserve their serialized input, not necessarily all biological information (e.g. protein 3D structure).

| Modality | MAMMAL input (as described in review) | Proposed H-Net input | Fit for non-uniform dynamic chunking |
| --- | --- | --- | --- |
| Small molecules | Canonical SMILES | SAFE (fragment-ordered SMILES) + intact chemistry tokens (Cl, Br, [nH], @@) | Weak on short canonical SMILES; potentially stronger on SAFE and long peptides/macrocycles. |
| Proteins and antibodies | Amino-acid sequence (no explicit 3D structure) | Raw 1-letter residues, or paired AA + Foldseek 3Di | Strong candidate: long sequences with contiguous motifs, helices/strands, CDR loops and Pfam domains. |
| Protein + SMILES pairs | Concatenated prompt with domain tags | [PROTEIN] + [SAFE/SMILES] under shared global compression budget | Test whether the router compresses long protein regions while retaining small-molecule resolution. |
| Gene expression | Gene IDs + continuous scalars | Set/pathway-aware pooling rather than contiguous chunking | Poor fit for naive 1D chunking: co-regulated genes can be scattered across arbitrary ordering. |

## 3. Core 1D architectural theories

These are proposals, not implemented or validated findings.

1. **Bidirectional span-pooled H-Net (fix the half-blind chunk).** Standard causal H-Net forms a chunk vector at its start without seeing later tokens in that span (“New” without “York”). Use a bidirectional outer encoder (Bi-Mamba, Bi-GRU, or local sliding-window attention) and attention-pool all tokens inside each variable-length span, so the main Transformer receives a full-span summary.
2. **Masked-span MLM + skip-connection bottleneck.** In next-byte prediction, the fine-grained residual skip can solve local syntax without relying on main Transformer chunks. Mask contiguous 5–15-token spans and test heavy skip dropout to make compressed representations carry more of the information. Compare no-skip readouts directly.
3. **Non-uniform global-budget compression (“New York” allocation).** Target an average realized compression (e.g. 5–6×) rather than rigid local width. Allow the router to allocate large chunks to redundant regions and finer chunks to high-information regions: helices/linkers/scaffolds vs. active sites, CDR-H3 or a short ligand alongside a long protein. These allocation patterns are hypotheses to evaluate rather than assumptions.
4. **Training-only structural/relation supervision (1D inference).** Add lightweight auxiliary losses for bond-type/ring closure on SMILES and DSSP secondary structure or Foldseek 3Di boundary guidance on proteins. Keep inference sequence-only in the training-only variant.

## 4. Strengthening the SMILES track

1. **Separate length from 1D non-contiguity:** Add static BPE / SMILES Pair Encoding (SPE) matched to ~5.9 bytes/token (three seeds). Compare short drug-like molecules (~55 B) with long peptides, macrocycles and natural products (150–600+ B), and canonical SMILES with SAFE.
2. **Explicit bond-type/ring-closure auxiliary head:** Use RDKit to produce training targets only. Predict atom-pair bond order (none/single/double/triple/aromatic), same-ring membership and graph distance from main Transformer representations. Preserve intact chemical lexemes and use bidirectional span pooling. The review also flags stereochemistry and ring-closure retention.
3. **Direct no-skip stage-2 relation probe:** Freeze the encoder and probe compressed stage-2 vectors alone, excluding decoder skips, for bond-order F1, ring/aromaticity accuracy and near-tie constitutional-isomer retrieval. This directly tests what the compressed representation retains.

## 5. Standalone protein H-Net track

Proteins are a promising testbed because sequences are long (256–1,024+ residues), with multiscale biological structure and gold-standard functional/structural probes. At 5× compression, the quadratic attention term in the compressed backbone is reduced by 25× in the idealized length-only calculation; this does not imply 25× end-to-end speedup.

### Four testable standalone protein theories

- **P1. Non-uniform biological resolution:** Using held-out DSSP secondary structure, Pfam domains and antibody FR/CDR labels for evaluation, test whether learned bidirectional H-Net allocates larger chunks to regular helices, linkers and FR scaffolds, and finer chunks (1–3 residues) to loops, domain boundaries, active sites and CDR-H3.
- **P2. Relation retention via long-range 3D contact recovery:** Test whether a ~5× compressed main Transformer preserves long-range contacts (sequence separation >=24, Precision@L/5 on held-out PDB/CATH) as accurately as an uncompressed residue Transformer, plus a no-skip stage-2 fold/localization probe.
- **P3. Single-point mutation sensitivity:** Evaluate zero-shot mutation fitness on ProteinGym/FLIP and boundary stability under single-residue edits. Test whether bidirectional span-pooled H-Net avoids static BPE tokenization cascades without smearing mutations.
- **P4. Structure-guided routing:** (4A) use training-only supervision toward DSSP/3Di transitions with sequence-only inference; (4B) feed paired AA + 3Di directly to test if explicit 1D geometry helps chunks emerge. 4B is a separate structure-aware input variant, not the same sequence-only inference condition.

### Staged Modal + Codex execution plan (proposed, not launched)

| Stage | Scope/setup | Arms and metrics |
| --- | --- | --- |
| Stage 1 — core four-arm pretraining (~$15–$25 estimate) | 100K–250K UniRef50 / Swiss-Prot sequences (256–1,024 residues). Split by <=30% sequence identity or clustering, with leakage audited. Masked-span MLM. | ~45M parameters; ~5× realized compression for compressed arms. (1) uncompressed residue Transformer; (2) static BPE protein Transformer; (3) fixed-stride bidirectional span-pooled H-Net; (4) learned bidirectional span-pooled H-Net with global budget + skip dropout. Metrics: validation BPR vs. GPU wall time, peak VRAM, chunk length by DSSP/Pfam/CDR. |
| Stage 2 — diagnostic probes (reuse checkpoints) | Evaluate frozen Stage 1 checkpoints without additional pretraining. | No-skip stage-2 fold/localization probe; long-range contact Precision@L/5; ProteinGym/FLIP single-point mutation Spearman and boundary stability. |
| Stage 3 — structure-guided and multimodal (conditional on Stage 1/2) | DSSP/3Di variants and mini-MAMMAL [PROTEIN]+[SAFE/SMILES] drug-target interaction benchmark (TDC BindingDB / KIBA, cold splits). | Test whether shared global budget naturally retains fine ligand resolution while compressing protein, and whether it improves speed/accuracy against the matched uncompressed baseline. |

## 6. Practical checklist for steering coding agents (Codex)

- Finish one decisive four-arm comparison deeply (three seeds + static BPE baseline) before expanding tracks.
- Reject tiny downstream cohorts for backbone ranking; target thousands of held-out examples rather than ClinTox-sized cohorts with five or six minority examples.
- Run a regime check before spending GPU credits: sequence length sufficient for potential attention savings, simplest baseline included (histogram, BPE or ECFP4+GBDT), predeclared success criteria.
- Promote the 1M ChEMBL and Phase 6B results in the root README, distinguishing findings from proposals.

## 7. References and source links

- [Repository and ESOL / MoleculeNet pilot](README.md)
- [Project handoff](HANDOFF.md)
- [1M ChEMBL pretraining and transfer probes](hnet_smiles/MILLION_EXPERIMENTS.md)
- [Phase 6B cross-view molecular supervision](hnet_smiles/MOLECULAR_CONSISTENCY.md)
- [Controlled 100K deep comparison](hnet_smiles/DEEP_COMPARISON.md)
- [Batch calibration and stage-2 retrieval diagnostic](hnet_smiles/BATCH_CALIBRATION.md)
- [TPU chunking and skip connection analysis](hnet_smiles/TPU_NOTES.md)
- [Masked molecular graph reconstruction](mol_reconstruction/README.md)
- [Original H-Net replication](hnet_smiles/REPLICATION_NOTES.md)
- MAMMAL architecture and entity representations: [paper v3](https://arxiv.org/abs/2410.22367v3), [v1](https://arxiv.org/abs/2410.22367v1).

## Repository integration note

The source review's broad architectural and literature statements are hypotheses or review claims, not independently verified literature conclusions. The headline 1M and Phase 6B metrics were cross-checked against the existing experiment records. The original review's wording has been lightly qualified where needed: the measured 1M seconds are cumulative training-loop time (not end-to-end wall-clock time), performance versus fixed H-Net depends on the metric, sequence-only inputs do not guarantee full structural information, and the proposed protein experiment is not a direct comparison to the full 458M MAMMAL model. Stage 1 costs are estimates and should be re-budgeted before launch. No training run or model change was performed as part of adding this review.
