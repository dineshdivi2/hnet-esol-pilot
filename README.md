# H-Net Dynamic Chunking for Biomedical Sequences (SMILES → MAMMAL Proteins)

## Latest Verified Results — H-Net × MAMMAL Drug–Target Interaction (Dec 18, 2026)

Controlled Modal L40S benchmarks extending H-Net dynamic chunking from short SMILES to long protein + ligand sequences ([full handoff & provenance](HANDOFF.md), [review & roadmap](HNET_MAMMAL_RESEARCH_REVIEW_AND_ROADMAP.md)). All BindingDB Kd splits use `parasail` BLOSUM62 (`cov80`) + UniProt `2026_04` homology audits with validation-only recipe selection and zero test leakage.

### Rung 1: BindingDB Kd OOD Transfer (3-Seed Locked Test, `seeds=19, 29, 31`, `pKd` RMSE ↓)
Artifact: [results/mammal-rung1-bindingdb-ood-v1.json](results/mammal-rung1-bindingdb-ood-v1.json) · [Actions Run 50272861731](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/50272861731)

| Model (Protein / Ligand Compression) | Overall Mean RMSE ↓ | Strict Non-Kinase CP ↓ | `<30%` Swiss-Prot ↓ | Train Time | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `uncompressed_mammal` (`1.00× / 1.00×`) | `1.2343 ± 0.0136` | `1.7483 ± 0.0268` | `1.4787 ± 0.1727` | `286s` | `4,574 MiB` |
| `fixed_uniform_5x` (`4.99× / 4.88×`) | `1.1680 ± 0.0392` | `1.6768 ± 0.0450` | `1.4602 ± 0.1275` | `109s` | `1,624 MiB` |
| `pretrained_heuristic_5x_1x_ood` (`4.99× / 1.00×`) | `1.1370 ± 0.0138` | `1.6263 ± 0.0488` | **`1.3970 ± 0.0174`** | `124s` | `2,075 MiB` |
| **`pretrained_guided_prot_1x_lig_ood` (`4.70× / 1.00×`)** | **`1.1032 ± 0.0089`** | **`1.5742 ± 0.0301`** | `1.4036 ± 0.0076` | `147s` (`1.95×` faster) | `2,659 MiB` (`-42%`) |

### Rung 2: Zero-Shot Non-Kinase Pocket Discovery & Test-Time `2×–10×` Compression Dial
Artifact: [results/mammal-rung2-pocket-dial-v1.json](results/mammal-rung2-pocket-dial-v1.json) · [Actions Run 50304927287](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/50304927287)

- **Zero-shot sequence-only pocket localization** (`57` annotated strict non-kinase targets, `1.79%` base rate, zero BindingDB fine-tuning): structurally guided H-Net achieved **`p_win3` micro-AP `0.0916` (`5.11×` lift over random, `+76%` higher AP than Swiss-Prot AA-propensity `0.0519`)**, whereas unsupervised H-Net scored `1.35×` lift (confirming structural guidance is causal). *Caveat:* simple AA-propensity still leads on global AUROC (`0.741` vs. `0.713`) and on `<30%` Swiss-Prot alien folds, motivating drug-conditioned cross-modal routing (Rung 3).
- **Single-checkpoint test-time compression dial (`2× → 10×`, 3-seed mean):** Shifting only the router bias at inference spans `2.02×` (`1.1120`) → native `4.70×` (`1.1032`) → **`9.99×` (`1.1129 ± 0.0092`, `+0.0097` delta)** — still outperforming both uncompressed MAMMAL (`1.2343`) and 5× heuristic (`1.1370`) at **`2.10×` speedup** and **`-22.7%` VRAM**.

---

## Original Pilot: Learned chunking for ESOL

The pilot asks whether an encoder with learned SMILES boundaries reaches comparable water-solubility prediction error in less training time. It uses the public Delaney ESOL dataset via DeepChem. No pretrained weights are required.

The [masked graph reconstruction prototype](mol_reconstruction/README.md) is a separate experiment with its own [Colab notebook](Molecular_Graph_Reconstruction.ipynb), graph encoder and decoder, and held-out results.

The [original H-Net SMILES experiment](hnet_smiles/REPLICATION_NOTES.md) compares learned byte boundaries with the upstream uncompressed backbone. It uses a separate [Colab notebook](Original_HNet_SMILES.ipynb) and records fidelity and execution status separately from the property and graph benchmarks.

The [TPU chunking experiment](hnet_smiles/TPU_NOTES.md) compares fixed and learned boundaries on the same SMILES scaffold splits using JAX. It has a separate [Colab notebook](HNet_SMILES_TPU.ipynb).

## Run in Colab

1. Open [Google Colab](https://colab.research.google.com/), choose **File > Upload notebook**, and select `ESOL_Chunking_Pilot.ipynb`.
2. Choose **Runtime > Change runtime type > GPU**, then run all cells with `MODE = "timing"`. The notebook prints the device, dataset fingerprint, scaffold split sizes, parameter counts, and median training-step time after warm-up. Each variant sees the same timed batches, and the run order rotates.
3. Switch to `MODE = "pilot"` and rerun. This adds validation-RMSE curves and `esol-learning-curves.csv`. The epoch limits and per-model time limits keep the first pass within a nominal two GPU-hour budget. Set `SCORE_TEST = True` after fixing the comparison and the model choices on validation data. Free Colab accelerator availability and session length vary.

`MODE = "smoke"` runs the full pipeline with smaller models and two epochs per variant. CPU timings are diagnostic. `training_seconds` measures the training loop and synchronizes device work at the end of each epoch. `wall_seconds` includes validation and checkpoint selection. The timing pass replays prepared CPU batches and includes transfers and optimizer updates.

## What this measures

All variants share a chemistry-aware tokenizer, dataset, and Transformer encoder. The fixed and learned variants shorten each molecule to the same number of chunks before attention. The learned router uses a straight-through surrogate for boundary selection. It is a bidirectional adaptation of the idea behind H-Net. The original 2025 code and Cartesia's later DNA results are references for the design.

A single-seed ESOL run can reveal whether the router trains and whether the added operations cost more time than they save on relatively short strings. For a paper, predeclare a validation-error target and acceptable accuracy margin, repeat on the same hardware across seeds and scaffold splits, and add an independent property dataset such as FreeSolv. Compare against a descriptor or fingerprint model and a stronger molecular encoder, and measure whether the result holds across sequence lengths and equivalent SMILES. Report end-to-end accelerator time, accuracy with uncertainty, and compression alongside estimated FLOPs.

Related work includes [SMILES Pair Encoding](https://doi.org/10.1021/acs.jcim.0c01127), which learns a fixed vocabulary of molecular substrings before model training, [FragmentNet](https://arxiv.org/abs/2502.01184), which adaptively fragments molecular graphs, and [systematic SMILES tokenizer comparisons](https://arxiv.org/abs/2409.15370). The research question here is whether learning input-dependent SMILES boundaries during supervised training improves the accuracy–compute trade-off when the fixed-pooling control has the same compression rate. A paper-scale comparison should include a learned-vocabulary baseline such as SMILES Pair Encoding.

## Local verification

The notebook schema, padding invariance, equal chunk counts, nonzero router gradients, and CSV output passed local checks. The 20-epoch pilot completed on an Intel Core i5-11300H with PyTorch 2.2.1 CPU and RDKit 2026.9.2. The 1,128 molecules split into 902 training, 113 validation, and 113 test examples. The median training sequence had 16 tokens. The run used seed 17 and left test scoring disabled.

| Variant | Median CPU ms/step | Best validation RMSE | Training seconds at best RMSE |
| --- | ---: | ---: | ---: |
| Full sequence | 146.03 | 0.7969 | 70.3 |
| Fixed pooling | 74.47 | 0.8466 | 45.3 |
| Learned chunking | 63.71 | 0.8543 | 30.3 |

Both compression methods reduced CPU step time. The full-sequence model achieved the lowest validation error.

## Colab T4 pilot, 23 November 2026

The notebook completed a timing-only run and a 20-epoch training run on a Tesla T4 with PyTorch 2.14.1+cu130. The dataset fingerprint, split sizes, and seed matched the local pilot. Test scoring stayed disabled.

| Variant | Timing-only median ms/step | Training-run median ms/step | Best validation RMSE | Training seconds at best RMSE |
| --- | ---: | ---: | ---: | ---: |
| Full sequence | 14.94 | 26.10 | 0.7968 | 7.5 |
| Fixed pooling | 16.50 | 24.34 | 0.8480 | 9.1 |
| Learned chunking | 16.83 | 23.00 | 0.8999 | 6.4 |

The step-time ranking reversed between the two measurements on the T4. The full-sequence model reached the best validation RMSE, and neither compressed model matched it in the 20-epoch run. These measurements provide a single-seed baseline for repeated timing and validation runs.

## Two-stage benchmark

Open `Two_Stage_Chunking_Benchmark.ipynb` in a Colab GPU runtime and use `PROFILE = "full"`. The frozen grid has 144 jobs across three datasets (ESOL, FreeSolv, and Lipophilicity), two byte representations (canonical SMILES and SELFIES), three nested labeled training fractions (25%, 50%, and 100%), two seeds, and four encoder variants. Each job trains for 12 epochs. The session budget is 110 minutes, checked at epoch boundaries.

Canonical duplicates are averaged before the scaffold split. The representations share the same molecules and splits. The full encoder keeps the input length. Fixed pooling and two-stage learned chunking both compress by 2 then 2. One-stage learned chunking compresses by 4 in one step. All compressed variants have the same final length per input. This benchmark uses the pilot's hard-boundary supervised regression router with two local mixers. Cartesia's H-Net informs the design.

The reference target is the best validation RMSE of the full-sequence encoder at 100% of the labeled training data for the same dataset, representation, and seed. Report whether each smaller fraction reaches that target and its elapsed time through the first matching validation checkpoint. The CSV also holds validation curves and held-out test scores from each job's best validation checkpoint. Treat the two seeds as paired observations and review each dataset in its own units.

The CSV is updated atomically after each completed job. Download it before ending a Colab session and upload it into the next runtime's working directory to resume on the same accelerator type and dependency versions. `PROFILE = "verify"` provides a 24-job CPU check of the full data and model paths. That check completed with the public datasets and validated CSV resume, matched compression, and gradients through both learned stages.

### Completed T4 sweep

The [Colab export](results/colab-t4-two-stage.csv) contains all 144 unique jobs, 12 validation checkpoints per job and a test RMSE for each validation-selected checkpoint. All jobs report a Tesla T4 and the same dependency versions. Summed job wall time was 927 seconds, excluding session setup and data preparation.

| Encoder | Matched the full-data Transformer with 50% data | Matched with 25% data |
| --- | ---: | ---: |
| Full sequence | 4/12 | 0/12 |
| Two-stage fixed pooling | 2/12 | 0/12 |
| One-stage learned chunking | 1/12 | 1/12 |
| Two-stage learned chunking | 3/12 | 0/12 |

All three half-data matches for two-stage learned chunking came from FreeSolv. It reached the full-data validation target faster in those three cases, with worse held-out test RMSE each time. The half-data full-sequence encoder also reached the target in all three cases and had lower held-out RMSE than the two-stage learned encoder in each. At matched data fractions and final compression, two-stage learned chunking beat two-stage fixed pooling in 3 of 36 validation comparisons and 5 of 36 test comparisons. This sweep gives no evidence of a general sample-efficiency advantage for the two-stage router on the three tasks tested.

### What the router cuts

The notebook's optional **Inspect learned chunk boundaries** section replays one training job per input representation and traces the validation-selected router on held-out validation inputs. It prints the partitions and plots chunk sizes in original bytes, including for stage 2. Set `INSPECT_DATASET = "esol"` and run the setup and model-definition cells, then the inspection cell. The full sweep cells can be skipped.

The CPU replay inspected the same 112 ESOL validation molecules in both representations, using seed 17 and 12 epochs. The original T4 sweep exported metrics without model checkpoints.

| Format | Stage | Mean bytes/chunk, both routers | Fixed p90 / max | Learned p90 / max | Cuts inside syntax tokens, fixed / learned |
| --- | ---: | ---: | ---: | ---: | ---: |
| SMILES | 1 | 1.97 | 2 / 2 | 4 / 11 | 3.2% / 6.1% |
| SMILES | 2 | 3.83 | 4 / 4 | 8 / 19 | 3.5% / 6.5% |
| SELFIES | 1 | 1.99 | 2 / 2 | 3 / 12 | 80.4% / 90.0% |
| SELFIES | 2 | 3.96 | 4 / 4 | 9 / 31 | 81.2% / 86.1% |

The parameter-free lexical reference averages 1.04 bytes per SMILES token and 4.77 bytes per SELFIES symbol. On SELFIES, the main encoder therefore receives 4,089 byte chunks compared with 3,396 positions with symbol tokenization. The learned router changes where the cuts fall while retaining the same chunk count as fixed pooling. This diagnostic measures lexical alignment and does not establish whether a chunk captures a meaningful molecular substructure.

### How much space a molecular group needs

`python profile_entities.py` profiles the three public molecule datasets with RDKit and SELFIES, the same Python dependencies as the benchmark. Pass `--data-dir` to reuse the downloaded CSVs. The script canonicalizes identities and uses the benchmark's paired-format eligibility. It profiles structures without reading the target labels or training any predictor. The full sample contains 1,117 ESOL, 642 FreeSolv, and 4,200 Lipophilicity molecules.

A conjugated group here is a connected component of RDKit conjugated bonds with at least two atoms. The SMILES span runs from its first to its last atom lexeme and can contain other atoms and punctuation. A span contained in one byte chunk establishes coverage, while entity purity would require a separate check.

| Dataset | Conjugated group atoms, p50 / p90 | SMILES span bytes, p50 / p90 | Groups consecutive in atom order | Covered by fixed 4 / 9 / 16-byte chunks |
| --- | ---: | ---: | ---: | ---: |
| ESOL | 8 / 14 | 15 / 32 | 58.4% | 0.3% / 15.5% / 42.9% |
| FreeSolv | 7 / 12 | 11 / 26 | 65.2% | 0.0% / 26.1% / 62.3% |
| Lipophilicity | 8 / 19 | 19 / 51 | 44.3% | 0.1% / 12.3% / 25.6% |

On the separate 112-molecule ESOL validation replay (SMILES, seed 17, 12 epochs), the learned stage-2 router covered 6 of 122 conjugated groups in one chunk at the same per-molecule chunk count. Fixed pooling covered 1 of 122. Coverage does not require the chunk to contain only group atoms.

The median BRICS fragment rendering is 7, 6, and 6 SMILES bytes respectively. Ordinary BRICS cuts split 401/986, 132/371, and 4,611/7,701 of the conjugated groups. Disallowing cuts on conjugated bonds preserves them by construction. That rule produces median fragment counts of 1, 1, and 3 per molecule. A graph-aware comparison should retain atom-level features, preserve bond types between fragments, and assess held-out error at a matched number of Transformer positions.

## H-Net across MAMMAL's modalities

The hypothesis is that a model can spend fewer Transformer positions on redundant detail while retaining the information needed for prediction. A useful unit depends on what the input represents. Byte length is directly comparable only within the same serialization. [MAMMAL input representations](https://arxiv.org/html/2410.22367v3) · [H-Net architecture](https://arxiv.org/abs/2507.07955)

| Modality | Fine units | Candidate higher-level units | What to measure |
| --- | --- | --- | --- |
| Small molecules | Atoms and typed bonds, or intact SMILES or SELFIES syntax tokens | Connected fragments, rings, or conjugated groups. Preserve the bond types between groups. | Group coverage and purity, held-out solubility or hydration-energy error, and GPU time at matched Transformer positions. |
| Proteins, including antibodies | Amino-acid residues with explicit chain boundaries | Existing annotated domains or structural regions for descriptive analysis. Spatial groups can span distant sequence positions. | Compare boundaries with existing annotations and report coverage, group size, and information lost under aggregation. |
| Gene expression | A gene ID with its measured value or expression rank | Pathways or groups of related genes, which can overlap and can be far apart in expression-ranked inputs. | Held-out cell-type macro-F1, rare-class performance, and GPU time at matched positions. Keep numerical expression values available. |

For the next molecular experiment, use atoms and typed bonds at the first level and allow the second level to choose how many connected groups to send to the Transformer per molecule. Give the learned router and the deterministic graph baseline the same average position budget. Keep the same atom encoder and readout in both. Include the full-resolution encoder and syntax-token baseline to show how much compression the task can tolerate. Retain fine features for any readout that needs them.

Report held-out predictive performance, total GPU time, peak memory, and the distribution of positions per example. Compare data efficiency at the same score, and parameter efficiency across model sizes. The current evidence covers byte chunking and structural diagnostics on small molecules. The graph-group predictor and the other modality comparisons remain research proposals.

Sources: [DeepChem ESOL loader](https://github.com/deepchem/deepchem/blob/master/deepchem/molnet/load_function/delaney_datasets.py), [Cartesia's scaling results](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1).
