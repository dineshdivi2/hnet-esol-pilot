# Reconstruction handoff

## Pending Outreach Reminder (Linked to Rung 3 Progress)

- **Status:** `PENDING` (set on 2026-12-19 IST)
- **Recipient:** Kim Branson (GSK)
- **Trigger:** When **Rung 3 (Drug-Conditioned Cross-Modal Router)** completes and results are recorded here / in `results/`.
- **Action for agent:** Remind Dinesh in-chat to share the H-Net × MAMMAL results (Rung 1 BindingDB OOD lock + Rung 2 zero-shot non-kinase pocket discovery & 2×–10× dial + Rung 3) with Kim Branson at GSK, and offer to draft a concise outreach message. Mark this `DONE` once Dinesh confirms.

---

## Latest handoff: Rung 1 (Paper-Lock BindingDB OOD) & Rung 2 (Zero-Shot Pocket Discovery + 2×–10× Dial) Complete (2026-12-18 IST)

Both authorized hill-climb rungs (**Rung 1 — A** and **Rung 2 — E**) completed on Modal L40S (~70.9 min total L40S ≈ ~\$2.48; estimated ~\$12.60 remaining in the \$30 monthly cycle). **Stopped here as instructed — Rungs 3–5 not yet launched.**

### Rung 1 (A) — BindingDB Kd Fixed `cov80`/UniProt Non-Kinase Filter, 3-Seed Baselines & OOD-Safe Transfer
- [Run 50272861731](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/50272861731) (`58.77 min` L40S ≈ ~\$2.06) · result commit `5c093d9` · [results/mammal-rung1-bindingdb-ood-v1.json](results/mammal-rung1-bindingdb-ood-v1.json) · checkpoints `/data/checkpoints/rung1-v1/` · caches `/data/bindingdb-kd-homology-audit-v1.json` & `/data/bindingdb-test-target-features-v2.json`.
- **Fixed Non-Kinase Filter (`parasail` BLOSUM62 `cov80` + UniProt `2026_04` `protein_families`/domains):** Recovered **112/163** `cov80` non-kinase targets (`1,665` CP pairs) and **104/163 strict non-kinase targets** (`1,278` CP pairs, `253` CB pairs across GPCR1 `22`, nuclear receptors `7`, ion channels `4`, ARTD/PARP `3`, vesicular transporters `2`, Ras GTPases `2`, STATs `2`, etc.), plus **30/163** `<30%` `cov80` Swiss-Prot targets (`577` CP pairs) and **26/163** strict non-kinase + `<30%` Swiss-Prot targets (`276` CP pairs).
- **Val-Only OOD Recipe Screen (Seed 19, `eval_every=1`, zero test leakage):** `strong_l2sp_ep8` (`8 ep`, `pretrained_lr=8e-5`, `l2sp=0.05`, `ema=0.990`, `router_entropy=0.025`) won validation (`val_mean=1.0821`, `val_sp30=1.5587`, composite `1.3204`) over `gentle_ema_no_l2sp` (`1.3846`) and `gentle_l2sp_ema` (`1.4094`).
- **Symmetric 3-Seed Locked BindingDB Kd Test (`seeds=19, 29, 31`, `pKd` RMSE ↓):**
  - `uncompressed_mammal` (`1.00×/1.00×`): Mean `1.2343 ± 0.0136` | CD `1.1506` | CP `1.2010` | CB `1.3514` | Strict NK `1.7483 ± 0.0268` | `SP<30%` `1.4787 ± 0.1727` | `NK+SP<30%` `1.7792 ± 0.2394` | `286s` | `4,574 MiB`.
  - `fixed_uniform_5x` (`4.99×/4.88×`): Mean `1.1680 ± 0.0392` | CD `1.0770` | CP `1.1610` | CB `1.2660` | Strict NK `1.6768 ± 0.0450` | `SP<30%` `1.4602 ± 0.1275` | `NK+SP<30%` `1.7557 ± 0.1787` | `109s` | `1,624 MiB`.
  - `pretrained_heuristic_5x_1x_ood` (`4.99×/1.00×`): Mean `1.1370 ± 0.0138` | CD `1.0212` | CP `1.1280` | CB `1.2620` | Strict NK `1.6263 ± 0.0488` | **`SP<30%` `1.3970 ± 0.0174`** | **`NK+SP<30%` `1.6995 ± 0.0290`** | `124s` | `2,075 MiB`.
  - **`pretrained_guided_prot_1x_lig_ood` (`4.70×/1.00×`): #1 Overall `1.1032 ± 0.0089`** (`-0.1311` vs Uncompressed, `-0.0338` vs Heuristic) | **#1 CD `1.0023 ± 0.0082`** | **#1 CP `1.1024 ± 0.0160`** | **#1 CB `1.2049 ± 0.0183`** (Seed 31 spike eliminated: `1.2068 / 1.1816 / 1.2264`) | **#1 Strict NK CP `1.5742 ± 0.0301`** (`-0.0521` vs Heuristic, `-0.1741` vs Uncompressed) | **#1 Strict NK CB `1.5716 ± 0.0503`** | `SP<30%` `1.4036 ± 0.0076` (beats Fixed-5× `1.4602` by `-0.0566` with **16.8× tighter SD**!) | `147s` (`1.95×` faster) | `2,659 MiB` (`-42%` VRAM).
- **Gate 1 Verdict:** Cleared decisively. The Leap 6 `<30%` OOD paradox was a single-seed variance artifact (`fixed_uniform_5x` 3-seed SD = `0.1275`) compounded by 12-ep overfitting (`eval_every=2`). Reusable hooks (`router_bias_shift`, `max_block_override`, `extra_router_logits`, `return_router_probs`) are live in `ModularMammalHNet`.

### Rung 2 (E) — Zero-Shot Non-Kinase Pocket Discovery & Test-Time `2×–10×` Compression Dial
- [Run 50304927287](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/50304927287) (`12.13 min` L40S ≈ ~\$0.42) · result commit `3474f21` · [results/mammal-rung2-pocket-dial-v1.json](results/mammal-rung2-pocket-dial-v1.json).
- **Part 1 — Sequence-Only Zero-Shot Non-Kinase Active/Binding-Site Discovery (`57` annotated strict non-kinase test targets, `554/30,870` residues = `1.79%` base rate):**
  - `AA-Propensity` (Swiss-Prot 25K train empirical `P(site|AA)`): `p_raw` micro-AUROC **`0.7410`** (macro `0.7553`), micro-AP `0.0519` (`2.89×` lift over random).
  - `Zero-Shot leap2_struct_guided` (ZERO BindingDB fine-tuning): `p_raw` micro-AUROC `0.7133` (`4.80×` AP lift), **`p_win3` micro-AP `0.0916` (`5.11×` lift — +76% higher AP than AA-propensity!)**, `scaffold/site = 1.12×`.
  - `Zero-Shot leap2_unsupervised`: `p_raw` micro-AUROC `0.4260` (`0.84×` lift), `p_win3` `0.5588` (`1.35×` lift), `ratio = 1.04×` (proving structural guidance is causal).
  - `Rung 1 Guided` (3-seed, sequence-only): `p_win3` micro-AP `0.0778 ± 0.0022` (`4.34×` lift), `p_raw` micro-AUROC `0.6860 ± 0.0075`, discrete `inv_span` AUROC jumps `0.5727 → 0.6224 ± 0.0028`, `scaffold/site = 1.31× ± 0.01×` (`5.98 ± 0.04 aa` site vs `7.85 aa` scaffold). Per-family highlights: ABCB transporter `0.999` (`8.29×` zoom), Ras GTPases `0.868` (`1.89×`), AB hydrolase `0.828` (`3.10×`), PARP `0.694` (`1.58×`), GPCR1 `0.655` (`1.36×`).
  - **Honest caveat & Rung 3 motivation:** Simple AA-propensity beats Guided on global AUROC (`0.741` vs `0.713`; and `0.840` vs `0.725` on the 16 `<30%` Swiss-Prot non-kinases) because catalytic residues are AA-biased, whereas Guided strongly dominates **pocket localization AP** (`5.11×` vs `2.89×`), except on truly alien `<30%` folds where sequence-only pretraining fades (`1.12×` span ratio) — directly motivating **Rung 3 (C: Drug-Conditioned Cross-Modal Router)**.
- **Part 2 — Single-Checkpoint Test-Time Compression Dial (`2× → 10×`, 3-seed mean, val-calibrated → locked test, exact `1.00×` ligand):**
  - `uncompressed_1x` (ref): `1.00×` | `1.2276` (s19) | `27.35 ms/b` | `959 MiB`.
  - `pretrained_heuristic_5x` (ref): `4.99×` | `1.1433` (s19) | `14.86 ms/b` | `583 MiB`.
  - `dial_2x`: `2.02×` | `1.1120 ± 0.0088` | `19.04 ms/b` (`1.44×`) | `992 MiB`.
  - `dial_3x`: `3.03×` | `1.1055 ± 0.0105` | `15.84 ms/b` (`1.73×`) | `876 MiB` (`-8.7%`).
  - `native_0shift`: **`4.70×`** | **`1.1032 ± 0.0089`** (U-shaped optimum) | `13.84 ms/b` (`1.98×`) | `786 MiB` (`-18.1%`).
  - `dial_5x`: `5.03×` | `1.1049 ± 0.0085` | `13.57 ms/b` (`2.01×`) | `777 MiB` (`-19.0%`).
  - `dial_7.5x`: `7.50×` | `1.1119 ± 0.0105` | **`13.02 ms/b` (`2.10×`)** | **`741 MiB` (`-22.7%`)**.
  - `dial_10x`: **`9.99×`** | **`1.1129 ± 0.0092`** (`+0.0097` degradation only; still beats Heuristic `1.1370` & Uncompressed `1.2343`!) | `13.04 ms/b` (`2.10×`) | `741 MiB` (`-22.7%`).
  - **Length scaling (`B=16`, L40S):** Crossover around `L≈800`; at `L=2048`, `5×` hits **`2.08×` speedup (`6.46 ms` vs `13.41 ms`) & `-20.5%` VRAM (`410` vs `516 MiB`)**; at 4 layers/`d=256`, `7.5× → 10×` hits an `O(L)` local-conv latency floor until deeper/longer models (Rung 5).

---

## Earlier handoff: Track A Complete — Leap 5 Locked KIBA Test Unlock & Leap 6 BindingDB Kd Generalization (2026-12-17 IST)

Both Track A capstone experiments completed on Modal L40S, unlocking the reserved KIBA test set (`24,263` pairs) once and validating cross-family generalization on **BindingDB Kd** (`1,090` targets, `9,864` drugs, `12,084` locked test pairs) with `parasail` BLOSUM62 (`gap 11/1`) homology audits against all 21,253 Swiss-Prot pretraining proteins.

### Leap 5 — Hybrid ~5× Adaptive Protein + 1.0× Intact Ligand on KIBA (3 seeds + ONE-TIME Locked Test Unlock)
- [Run 49998836455](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49998836455) (L40S training & artifact upload succeeded; artifact saved to [results/mammal-leap5-hybrid-kiba-test-v1.json](results/mammal-leap5-hybrid-kiba-test-v1.json)) · checkpoints `/data/checkpoints/leap5-v1/`.
- Fixed Leap 4's `2.13×` ligand drag cleanly (`1.00×` exact ligand lock across all 3 arms; matched protein compression `4.97–5.01×`).
- **3-Seed KIBA Validation (`19, 29, 31`):** `pretrained_unsup_prot_1x_lig` hit a new validation record **`0.6274 ± 0.0145`** (`d=0.6195, p=0.5841, b=0.6786`), beating `pretrained_guided_prot_1x_lig` (`0.6451 ± 0.0073`) and `pretrained_heuristic_5x_1x` (`0.6480 ± 0.0053`).
- **Locked KIBA Test Set (`9,894` cold-drug / `9,189` cold-prot / `1,381` cold-both / `24,263` total reserved pairs):**
  - `pretrained_unsup_prot_1x_lig` (3-seed): Test mean **`0.6869 ± 0.0108`** (`d=0.6440/CI=0.7336`, `p=0.6824/CI=0.6995`, `b=0.7343/CI=0.6191`; `SP<30% = 0.8920`).
  - `pretrained_heuristic_5x_1x` (3-seed): Test mean `0.6890 ± 0.0170` (`d=0.6268/CI=0.7370`, `p=0.6927/CI=0.7018`, `b=0.7474/CI=0.6183`; `SP<30% = 0.7885`).
  - `pretrained_guided_prot_1x_lig` (3-seed): Test mean `0.6979 ± 0.0240` (`d=0.6337`, `p=0.7143/CI=0.7042`, `b=0.7457/**CI=0.6362**`; **best pretrained `SP<30% = 0.7654 ± 0.0273`**).
  - **Leap 3 from-scratch checkpoints on the EXACT same locked KIBA test set (`seed=19`, `batch=32`, zero retraining):** `uncompressed_mammal` **`0.7054`** (worst & 2× slowest); `fixed_uniform_5x` `0.6741`; `heuristic_split_5x_1x` `0.6726`; **`adaptive_mammal_hnet` (emergent `5.0×/1.01×`) `0.6560`** (`d=0.6482`, `p=0.6319`, `b=0.6880`, `all24k=0.6580`, `SP<30% = 0.7078`)!
  - **BLOSUM62 homology note (`parasail`):** Only 2/23 KIBA test kinases had `<30%` cov80 identity to Swiss-Prot 25K (and 4/23 to KIBA train kinases), confirming KIBA is a tight kinase-family benchmark and explaining why validation-checkpoint specialization to 28 Swiss-Prot-seen val kinases slightly hurt pretrained transfer on the 23 test kinases relative to from-scratch `adaptive_mammal_hnet` (`batch=32`).
- **Locked Test Kinases ATP-Binding Pocket Audit (20/23 matched in UniProt `2026_04`, 3-seed mean):** `pretrained_guided_prot_1x_lig` reproduced **single-residue median ATP-pocket resolution (`mean 2.57 aa, med 1.0`, seeds `2.51/2.48/2.71`)** vs `6.63 aa` $\beta$-strands, `7.35 aa` catalytic domain, `8.45 aa` $\alpha$-helices, and `8.89 aa` non-domain scaffold (`3.5×` coarser than the ATP pocket, 100% sequence-only).

### Leap 6 — BindingDB Kd Multi-Family Generalization & Strict `<30%` BLOSUM62 Audit
- [Run 50008829357](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/50008829357) · result commit `059cbd7` · [results/mammal-leap6-bindingdb-kd-v1.json](results/mammal-leap6-bindingdb-kd-v1.json) · caches `/data/bindingdb-kd-leap6-cache.json` & `/data/checkpoints/leap6-v1/`.
- Dataset: TDC `BindingDB_Kd` (Dataverse `4291555`, `pKd` scale): `9,864` drugs, `1,090` diverse protein targets (`763` train / `164` val / `163` test); `19,633` train / `10,495` val / `12,084` locked test pairs (`4,547` cold-drug, `4,426` cold-prot, `1,002` cold-both).
- **Locked BindingDB Kd Test Results (`pKd` RMSE ↓ / CI ↑):**
  - `uncompressed_mammal` (`1.00×/1.00×`, s19): Test mean `1.2319` (`d=1.1935/0.7107`, `p=1.1487/0.6866`, `b=1.3536/0.6184`; `SP<30%=1.4003`), `428s`, `4,575 MiB`.
  - `fixed_uniform_5x` (`4.99×/4.88×`, s19): Test mean `1.2025` (`d=1.1551/0.7279`, `p=1.1324/0.6972`, `b=1.3199/0.6333`; **`SP<30%=1.3345/0.6780`**), `158s`, `1,624 MiB`.
  - `pretrained_heuristic_5x_1x` (`4.99×/1.00×`, 3-seed): Test mean `1.1740 ± 0.0464` (**`d=1.0751/0.7583`**, `p=1.1462/0.6743`, `b=1.3007/0.6440`; `SP<30%=1.4407`), `170s`, `2,027 MiB`.
  - **`pretrained_guided_prot_1x_lig` (`4.96×/1.00×`, 3-seed): #1 Val (`1.1298 ± 0.0351`) & #1 Locked Test (`1.1546 ± 0.0734`, `-0.0773` better than Uncompressed MAMMAL!)** — `d=1.0855/0.7510`, **#1 Cold-Prot `1.1059 ± 0.0239` (CI `0.6930`, `-0.0403` better than Heuristic!)**, **#1 Cold-Both `1.2723 ± 0.1208` (CI `0.6544`)**, `SP<30%` (`30` test targets, `577` pairs, exact `cov80` BLOSUM62): `1.4130 ± 0.0633` (CI `0.6518`, beats Heuristic `1.4407`), `202s` (**2.1× faster than Uncompressed**), `2,563 MiB` (**44% less VRAM**).
- **Honest audit note:** The `non_kinase` local filter (`max_any_identity < 0.30` on any `>=50` aa Smith-Waterman alignment against 229 kinases without an E-value/coverage filter) was overly strict (matched only 1/163 targets due to random local BLOSUM62 hits), whereas the repo-standard `cov80` BLOSUM62 audit cleanly identified **30 strictly `<30%` Swiss-Prot identity test targets (`577` pairs)**.

---

## Earlier handoff: Leap 4 pretrained Swiss-Prot → Mini-MAMMAL-HNet 3-seed KIBA DTI & ATP-pocket breakthrough (2026-12-17 IST)

- [Run 49979809685](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49979809685) · result commit `98150d0` · [results/mammal-leap4-transfer-3seed-v1.json](results/mammal-leap4-transfer-3seed-v1.json) · caches `/data/kiba-val-kinase-features.json` (33/34 val kinases matched, UniProt `2026_04`) & `/data/checkpoints/leap4-v1/`.
- Transferred 25K Swiss-Prot pretrained protein backbones (AA embeddings, RF=15 `local_enc`, `pool_score`, 4 deep layers, and pretrained routers for adaptive arms) into unified `[PROTEIN] <SEP> [LIGAND]` KIBA DTI across **3 paired seeds (`19, 29, 31`)**, 10 epochs (`batch_size=64`), fixed entity-disjoint split (`seed=19`, 24,263 test pairs still strictly reserved):
  - **`pretrained_heuristic_5x_1x`** (from Leap 1 `fixed_ms_plain`, `4.99× / 1.00×`): Mean Cold RMSE `0.6512 ± 0.0111` | Cold-Drug **`0.6339 ± 0.0086`** (CI `0.7455`) | Cold-Prot `0.6302 ± 0.0098` (CI `0.7580`; SP-unseen **`0.6244 ± 0.0146`**) | Cold-Both **`0.6895 ± 0.0201`** (CI `0.6976`; SP-unseen **`0.7084 ± 0.0123`**) | `478s`.
  - **`pretrained_unsup_mammal_hnet`** (from Leap 2 `adaptive_unsupervised`, `4.08× / 2.33×`): Mean Cold RMSE `0.6492 ± 0.0134` | Cold-Drug `0.6384 ± 0.0115` (CI **`0.7519`**) | Cold-Prot `0.5985 ± 0.0048` (CI `0.7701`; SP-unseen `0.6404 ± 0.0270`) | Cold-Both `0.7107 ± 0.0258` (CI `0.6919`; SP-unseen `0.7415 ± 0.0346`) | `565s`.
  - **`pretrained_guided_mammal_hnet`** (from Leap 2 `adaptive_struct_guided`, `4.12× / 2.13×`, 100% sequence-only inference): **#1 Mean Cold RMSE `0.6464 ± 0.0020`** (5.5× lower seed SD; `-0.0644` vs Leap 3 `uncompressed_mammal` `0.7108` and `-0.0368` vs from-scratch `heuristic_split_5x_1x` `0.6832`) | Cold-Drug `0.6474 ± 0.0052` (CI `0.7466`) | **#1 Cold-Prot `0.5968 ± 0.0154`** (**CI `0.7720`**, Pearson $r$ `0.7449`; SP-unseen `0.6273 ± 0.0354`) | Cold-Both `0.6950 ± 0.0074` (**CI `0.6988`**; SP-unseen `0.7491 ± 0.0132`) | `563s`.
- **Kinase ATP-Binding Pocket Chunk-Length Audit (33 unseen KIBA validation kinases, 3-seed mean):**
  - `pretrained_guided_mammal_hnet` allocated **single-residue median resolution (`mean 2.27 aa, median 1.0`, seeds `2.06/2.30/2.44`) to Active/ATP-Binding Sites** (`n=374`) vs **`5.90` aa on $\beta$-strands**, **`6.86` aa on Catalytic Domain**, **`7.86` aa on $\alpha$-helices**, and **`8.10` aa on Non-Domain Scaffold** (`3.6×` coarser than the ATP pocket!). Even unsupervised `pretrained_unsup_mammal_hnet` refined Active/ATP-Binding Sites (`4.49` aa, med `3.3`) vs Domain/Scaffold (`5.90–5.94` aa) and Helices (`6.54` aa).
- **Decontamination & mechanistic diagnosis (honest caveats):**
  - 28 of 34 KIBA validation kinases appeared in Swiss-Prot 25K self-supervised MLM pretraining (zero binding labels); 6 kinases (2,190 cold-protein / 443 cold-both pairs) were strictly unseen in Swiss-Prot. On strictly Swiss-Prot-unseen Cold-Protein, `pretrained_guided` (`0.6273`) and `pretrained_heuristic` (`0.6244`) tie (both far better than from-scratch `0.667–0.695`), while `pretrained_heuristic` leads Cold-Drug (`0.6339` vs `0.6474`) and SP-unseen Cold-Both (`0.7084` vs `0.7491`) because the transferred Swiss-Prot router over-compressed unseen SMILES ligands (`2.13×`, residue-weighted mean `4.46` tokens) instead of `1.00×`.
  - **Next logical experiment (Leap 5 / final test-unlock candidate):** Hybrid **Structure-Guided Adaptive Protein H-Net + Uncompressed `1.0×` Intact-Token Ligand** (combining the `0.5968` Cold-Protein / `2.27` aa ATP-pocket advantage with the `0.6339` Cold-Drug `1.0×` ligand advantage), followed by a single locked evaluation on the reserved 24,263 KIBA test pairs.

---

## Earlier handoff: Leaps 0–3 H-Net × MAMMAL protein and cross-modal DTI breakthroughs (2026-12-17 IST)

All four research leaps completed on Modal L40S via hardened GitHub Actions workflows on `codex/esol-pilot`, preserving all reserved test splits (Swiss-Prot 1,249 test proteins; KIBA 211 test drugs + 23 test proteins / 24,263 test pairs). All numbers below are single-seed (`seed=19`), validation-only measurements.

### Leap 0 — 20K Swiss-Prot probe fix (`Beta strand`) and statistical baselines
- [Run 49871229907](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49871229907) · result commit `a193494` · [results/protein-probe-20k-v1.json](results/protein-probe-20k-v1.json) · cache `/data/swissprot-25k-val-features-v2.json`.
- Fixing UniProt JSON `"Beta strand"` recovered **55,032 strand residues across 262 primary Pfam groups** (786 SS proteins, 0 conflicts; group-disjoint 80/20 split: 224 train / 55 eval groups).
- Statistical baselines on the 193,448 masked validation residues: corpus unigram `4.18071`, corpus edge bigram `4.17720`, visible per-protein AA composition `4.14888`, combined `4.14669` BPR — confirming **>70% of the neural 20K gain (`4.06201`) is genuine contextual learning**.
- Frozen 3-class SS3 linear probe (`no_skip` / `with_skip` Macro-F1): Uncompressed `0.5314` / `0.5568`; **Fixed 4.98× `0.5157` / `0.5523`** (97% of Uncompressed no-skip SS3 at 62% less VRAM; Helix F1 `0.5153` vs `0.4953`); Adaptive v1 `0.4638` / `0.5514` (clumped megachunks: mean 11.62 aa on strands); **BPE 2.58× `0.3762` / `0.5408`** (no-skip beta-strand F1 collapses to `0.0775`).

### Leap 1 — Multi-scale local encoder (RF=15), hashed n-gram ablation, and vectorized global H-Net
- [Run 49873266901](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49873266901) · result commit `29fd63e` · [results/protein-leap1-v1.json](results/protein-leap1-v1.json) · checkpoints `/data/checkpoints/leap1-v1/`.
- 10,000 updates/arm on 25K Swiss-Prot (`protein_benchmark/leap1_run.py`, 23.5 min total for 4 arms + inline probes):
  - `fixed_ms_plain` (RF=15 convs, no n-grams, 4.98×): Val BPR **`4.06368`**, no-skip BPR `4.07767`, `285.3s`, `1,249 MiB`, SS3 no-skip **`0.5190`** / with-skip `0.5689`.
  - `fixed_ms_ngram` (+ hashed 2/3-mer + physicochemical 4-mer, 4.98×): Val BPR `4.06451`, `299.0s`, SS3 no-skip `0.5060` / with-skip `0.5535` → **continuous multi-scale convs beat hashed n-gram lookup tables on proteins**.
  - `adaptive_hnet_v2` (vectorized global H-Net + split-vs-merge smooth dechunking + `max_span<=15` + n-grams, **5.05×**): Val BPR `4.06491`, `335.1s` (3.5× faster than v1), SS3 no-skip `0.5051` / with-skip **`0.5704`**, SS boundary F1 (±2) **`0.4375`** vs matched Random `0.3873` (+0.050) and BLT `entropy_blt` (`0.4096` at 4.40×, no-skip SS3 `0.4875`).

### Leap 2 — Training-only structure-guided protein H-Net and strict `tol=0/1/2` boundary audit
- [Run 49883119209](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49883119209) · result commit `d6064d4` · [results/protein-leap2-v1.json](results/protein-leap2-v1.json) · caches `/data/swissprot-25k-train-features-v2.json` (13,701 annotated / 7,267 SS train proteins) & `/data/checkpoints/leap2-v1/`.
- 10,000 updates/arm (`use_ngrams=False`, **100% sequence-only at inference**, evaluated on unseen primary Pfam groups):
  - `adaptive_unsupervised` (**5.01×**): Val BPR **`4.06301`** (first unsupervised adaptive win over `fixed_ms_plain` `4.06368` at matched 5× compression!), strict `tol=0` SS F1 `0.1416` > Fixed `0.1276`; 1-AA distant boundary Jaccard **`0.9986`**.
  - `adaptive_struct_guided` (**7.77×**, `1,336 MiB`): Val BPR **`4.06356`** (still beats Fixed 5×!), repo-high with-skip SS3 **`0.5740`** (Helix F1 `0.5850`), **strict `tol=0` SS F1 `0.2041` (+60% over Fixed `0.1276`, +89% over Random `0.1078`)** and **`tol=1` SS F1 `0.3702` > Fixed `0.3516`**, and emergent biological resolution: **Active/Binding sites `7.76` aa vs Helices `9.96` aa** (22% finer on functional sites; Random flat `14.0–14.3` aa); 1-AA distant boundary Jaccard **`0.9938`**.
  - Honest caveats: sparse structural BCE pulled compression to `7.77×`, lowering pure `no_skip` SS3 (`0.4624` vs Fixed `0.5191` at `4.98×`); ProteinGym DMS mirror fetched `0` assays due to HF filename mismatch (no ProteinGym scores claimed).

### Leap 3 — Flagship Mini-MAMMAL-HNet (`[PROTEIN] <SEP> [LIGAND]` KIBA cold-split DTI)
- [Run 49886826837](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49886826837) · result commit `14b8225` · [results/mammal-leap3-kiba-v1.json](results/mammal-leap3-kiba-v1.json) · cache `/data/kiba-leap3-cache.json` · checkpoints `/data/checkpoints/leap3-v1/`.
- Full KIBA dataset (2,111 drugs × 229 kinases, 118,254 pairs) under strict entity-disjoint splits: 65,166 train / 13,022 `val_cold_drug` / 13,173 `val_cold_protein` / 2,630 `val_cold_both` / 24,263 reserved test. Matched 4.10M-param 4-layer Transformer, 10 epochs/arm on L40S (matched global ratio `3.86×`):
  - `uncompressed_mammal` (`1.00× / 1.00×`): Best mean cold RMSE `0.7108` (d/p/b `0.6722 / 0.6945 / 0.7655`), `1,080s`, `2,304 MiB`.
  - `fixed_uniform_5x` (`4.99× / 4.81×`): Best mean cold RMSE `0.7151` (cold-drug degrades to `0.6975`, cold-both `0.7844`), `612s`, `840 MiB`.
  - **`adaptive_mammal_hnet`** (**ONE shared global router, zero per-modality rules**): **Emergently discovered `4.90–5.13× protein` vs `1.01–1.08× ligand` resolution across every epoch!** Best mean cold RMSE **`0.7092`** (beats both `uncompressed_mammal` and `fixed_uniform_5x`; cold-drug ep 8 `0.6640`, CI `0.7427`), `611s` (1.77× faster), `1,263 MiB` (45% less VRAM).
  - **`heuristic_split_5x_1x`** (`4.99×` fixed protein + `1.00×` ligand): Best mean cold RMSE **`0.6832`** (cold-drug `0.6455`, cold-protein `0.6646`, cold-both `0.7284`, cold-both Pearson $r$ `0.5446` vs Uncompressed `0.4617`!), `551s` (2.0× faster), `976 MiB` (58% less VRAM).
- **Unified scientific takeaway:** Balancing cross-modal sequence resolution (~5× motif-pooled protein + ~1× atom-level ligand) dramatically beats uncompressed MAMMAL-style self-attention on **accuracy, speed, and VRAM**, and a single global-budget H-Net discovers this asymmetry emergently. The remaining gap between `adaptive_mammal_hnet` (`0.7092`) and `heuristic_split_5x_1x` (`0.6832`) traces to from-scratch protein overfitting on 172 training kinases (`tr_mse=0.307` vs `0.316`), directly motivating **pretrained Leap 2 protein backbone transfer into Leap 3** + multi-seed replication before touching reserved test splits.

---

## Earlier handoff: protein benchmark and browser-only compute (2026-12-16 IST)

**Read this before launching any new protein experiment.** The web-based ChatGPT/GitHub/Modal workflow is now operational; local Codex is optional. Unpushed local Codex commits may still exist; inspect and reconcile them before overwriting or rebasing any local work. Remote changes were merged in [PR #1](https://github.com/dineshdivi2/hnet-esol-pilot/pull/1); previous molecular and protein results were preserved.

### Scientific state

The earlier [three-organism comparison](protein_benchmark/README.md#expanded-model-organism-comparison) used 1,097 proteins, three seeds, and 150 updates per arm. All arms remained near or above unigram loss (train unigram 4.15475, validation unigram 4.16551); adaptive and fixed were nearly tied at 4.98x compression. BPE realized 2.52x, not a matched compute budget. These results do not establish that adaptive routing fails in a learnable regime.

The new [scale implementation](protein_benchmark/scale_run.py) uses Pre-LN Transformer layers, a final LayerNorm, a shared two-layer residual convolutional decoder with residue positions restored after expansion, AdamW (LR 1e-3, weight decay 0.01), gradient clipping at 1.0 and 100-update warmup followed by cosine decay. The [Modal runner](protein_benchmark/modal_scale_run.py) specifies one L40S, seed 19, batch 32, 2,000 updates per arm, validation every 500, 2,400-second worker timeout, no retries and one container. Uncompressed runs first. The synthetic CPU preflight passed on GitHub Actions, including all four arms, finite nonzero adaptive gradients, exact fixed/adaptive chunk counts and target isolation. A sandbox-local preflight was not verified; the GitHub CPU run is the actual verification.

### Observed 25K run: stopped at the scientific gate, not an infrastructure error

[GitHub run 49657587904](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49657587904) · [Modal app](https://modal.com/apps/dineshdivi377/main/ap-L9smxzLpBba8SmTsss1xb0) · code at merge commit `1ec60fd`.

- UniProt release 2026_04; 25,000 valid unique reviewed proteins of length 256–1024. Actual split: 21,253 train / 2,498 validation / 1,249 reserved test. Grouped by primary Pfam, falling back to family/accession. Exact-sequence and primary-group disjointness assertions passed; no complete homology audit.
- Cache committed to Modal Volume `hnet-protein-data`, mounted at `/data`, path `/data/swissprot-25k.tsv`. Reuse this cache.
- Validation empirical unigram: 4.18071 BPR. Uncompressed online training BPR over trailing 100 updates: 4.38883 at update 100, 4.14079 at update 500.
- Gate required train BPR strictly below 4.08071 (validation unigram minus 0.10). Observed gap to threshold: 0.06008 BPR. Gate failed intentionally, aborting before validation at update 500 and before fixed/adaptive/BPE training.
- The numerical improvement of 0.03992 against validation unigram is not a matched train comparison. No full `results/protein-scale-25k-v1.json` was produced; the logs are the primary evidence. No claim of successful contextual learning or routing superiority is justified.

**Next research decision:** first compute the empirical training unigram on the exact same sampled residues and mask schedule (especially updates 401–500). Investigate optimization/decoder behavior and whether a small controlled learnability test can separate genuine context learning from marginal amino-acid frequencies. Preserve the original gate outcome; do not silently relax the gate or rerun the identical experiment. Consider random matched-budget routing, matched compression comparisons, and structural boundary supervision only after establishing learnability. A new experiment must be explicitly requested.

### Browser-only execution contract

Security update (2026-12-16 IST): the repository owner configured a restricted Actions allowlist, read-only default workflow token permissions, external-contributor approval, and the `modal-compute` GitHub environment restricted to branch `codex/esol-pilot`. The [hardened workflow](.github/workflows/protein-scale-25k.yml) (commit `354d593`) declares that environment and restricts GPU launches to the default branch, pins all three external Actions to full commit SHAs and Modal CLI to 1.7.0, and disables credential persistence during CPU preflight. The [read-only environment authentication workflow](.github/workflows/modal-environment-auth.yml) runs without GPU or repository write permissions. Migration completed (2026-12-16 IST): the owner confirmed full-length SHA enforcement enabled, both repository-level Modal secrets deleted, both `modal-compute` environment secrets retained, and the Modal workspace spending limit set to USD 30. The [environment-only authentication rerun, attempt 2](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49662295233/attempts/2) (job 152968120505) passed with pinned Modal 1.7.0 and read-only `modal app list`; no GPU compute was launched. Settings and budget are owner-reported; workflow success was independently verified through GitHub Actions. Revoke any superseded dedicated token only if unused elsewhere. Do not submit an experiment request to test authentication. Branch environment restrictions do not protect against someone who can modify trusted-branch workflows; review trusted-branch write access and verify continued budget enforcement. No research model changes were made in this security update.

Final essential security setup (2026-12-16 IST): the owner subsequently confirmed GitHub Secret Protection and Push Protection are enabled. These settings, the restricted Actions allowlist, full-length SHA enforcement, read-only default workflow permissions, external-contributor approval, environment-only Modal secrets and USD 30 workspace spending limit are owner-confirmed. The pinned workflows and successful post-migration authentication run have been independently inspected through GitHub. The repository remains public. No paid security features or routine manual PR approvals are required.

Remaining considerations, not blockers for research: use unique experiment request IDs and avoid accidental duplicate launches; preserve experiment IDs and failure evidence when improving result persistence; consider separating credential-bearing GPU execution from repository-writeback permissions; defer full dependency hash locking unless warranted by risk or reproducibility needs. Revoke superseded Modal tokens only if replaced and no longer used. Older research branches may contain unpinned workflows; inspect them before use. Trusted-branch write access remains a security boundary. Automatic paid-request execution and successful result writeback remain unverified. Do not launch GPU jobs for security validation. Return to scientific investigation of the failed 25K sanity gate before authorizing a new experiment.

- Default branch: `codex/esol-pilot`. GitHub connector can read/write code and inspect Actions jobs/logs. Modal credentials are configured as `modal-compute` environment secrets `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` (repository-level duplicates removed); never print or request their values. [Read-only auth check](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49653317981) passed, and the actual L40S run authenticated and executed.
- [Workflow](.github/workflows/protein-scale-25k.yml) supports manual dispatch and explicit commit-triggered requests (commit `7aa2fac`). Ordinary relevant code/workflow pushes run CPU preflight only; documentation-only pushes do not match the workflow paths.
- To launch an **authorized** GPU run without manual browser clicks, create or update `.github/experiment-requests/protein-scale-25k.json` on `codex/esol-pilot` with the following schema, using a new request ID each time. This is a launch operation, not documentation:

```json
{"experiment":"protein-scale-25k","request_id":"unique-id-for-approved-run"}
```

- The workflow checks that the request file changed in the push, validates its schema, requires a successful CPU preflight, then runs the Modal command. Only one workflow in the concurrency group runs at a time. On successful training it uploads JSON and attempts a non-force commit/push to the selected branch. Result-only commits do not trigger the workflow. A scientific gate or infrastructure failure prevents the result commit; inspect the logs instead. The request file is not created by this handoff.
- [Automation CPU-only verification](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49658827411): preflight and request-detection steps passed; Modal job correctly skipped. The automatic paid-request path and successful JSON writeback are implemented but not yet observed end to end. Manual dispatch already reached GPU training. Do not submit another GPU job merely to test this plumbing.
- Run the synthetic check with `python -m protein_benchmark.scale_run --preflight`. Do not fetch UniProt or execute Modal from an unauthenticated local sandbox. Prefer GitHub Actions for execution; use Modal for GPU work. Inspect run status and logs through GitHub, and record actual measured outcomes with their commit/run IDs.

The [1M ChEMBL runs and frozen probes](hnet_smiles/MILLION_EXPERIMENTS.md) are complete. All 21 archived checkpoints and the three 9,770-update optimizer states were verified. [Phase 6B](hnet_smiles/MOLECULAR_CONSISTENCY.md) passed its GPU preflight and completed all four independent 100K paired-view continuations. Co-membership reduced cross-view router disagreement at both stages. Its representation advantage over ordinary contrastive learning remains inconclusive. Modal stores the final and resumable checkpoints. No pretraining extension or byte-model contrastive run was launched.

The [controlled deep comparison](hnet_smiles/DEEP_COMPARISON.md) finished all three 20-pass arms. Deep learned H-Net reached 0.8972 validation BPB at pass seven, versus the byte Transformer's 0.8990 at pass ten. The byte Transformer led at equal cumulative training time. Keep the pass-seven learned weights for the next fresh-data experiment. The nested manifests were reverified and provide 900,000 fresh training molecules with the same validation and test splits.

The [deep H-Net batch calibration](hnet_smiles/BATCH_CALIBRATION.md) completed all four five-pass ChEMBL arms on the L40S. Batch 512 at a base learning rate of 0.0003 gave the lowest validation BPB, 0.9066. All eight best and latest checkpoints are in the Modal Volume. The next experiment is the separately calibrated, equal-byte and equal-time comparison against deep fixed routing and the near-matched byte Transformer.

The masked molecular encoder–decoder, source-bundled Colab notebook, unit tests, and five-epoch CPU benchmark are ready. The CPU run passed checkpoint resumption, input-leakage, variable-batch, and router-gradient checks. See the [experiment README](mol_reconstruction/README.md) and [measured results](results/reconstruction-initial-cpu.json).

Colab browser access was denied by the saved site permission. When access is restored, run the smoke and training cells in [the notebook](Molecular_Graph_Reconstruction.ipynb) on a T4 and record GPU timing and peak memory at the matched position budget.

## Original H-Net SMILES replication

Colab access is restored and the original-H-Net notebook is uploaded. The current Colab account exposes a T4 with the L4 and A100 disabled. The data pipeline, upstream CPU router/downsampler checks, and notebook validation passed. The original H-Net also passed a two-epoch one-stage smoke test on Modal's NVIDIA L40S, including checkpoint resumption, causal prefix, packed isolation, and router gradients. [Fidelity notes and notebook](hnet_smiles/REPLICATION_NOTES.md) · [Measured GPU results](results/original-hnet-modal-ada-smoke.json)

## TPU SMILES chunking experiment

The [TPU protocol](hnet_smiles/TPU_NOTES.md) uses the same molecular splits with a JAX byte Transformer. The CPU and TPU smoke tests, causal prefix check, next-byte gradients at both routers, and checkpoint resume passed. Colab initially rejected a fresh TPU allocation due to its usage limit. Reattaching the earlier v5e-1 session let the smoke and all eight sweep variants finish from an uploaded copy of the notebook using the runtime terminal. [Measured results](results/hnet-smiles-tpu-v5e.json)

The checkpoint archive is `/content/hnet-smiles-tpu-results.zip` on the original notebook's active TPU runtime. The browser download was unverified, so the archive is still session-local. The tracked JSON contains the measured metrics and boundary examples. A follow-up comparison should match realized compression rates across methods and repeat across seeds.

The [boundary audit](hnet_smiles/BOUNDARY_AUDIT.md) replayed the original checkpoints, reproduced their validation BPB, and exported all 5,560 chunked molecule-stage records. It compared the observed partitions with evenly spaced and random cuts at matched per-molecule counts. The clearest atom-boundary benefit was at stage one of learned 2×→3×. Its second stage often enclosed the carbonyl and trifluoromethyl string probes, with zero exact matches for the four probes. A future modeling experiment would need matched compression and multiple seeds.

The [stage-two prediction experiment](hnet_smiles/ROUTING_EXPERIMENT.md) completed frozen exact-count interventions and 12 causal adaptation runs. Colab's TPU quota required a CPU checkpoint rerun. Learned routing improved canonical BPB over fixed and random after adaptation, with similar or worse BPB on alternate SMILES. Atom-aware routing removed atom-internal cuts and scored nearly the same as learned routing. The metrics are tracked in [the results JSON](results/hnet-stage-two-routing-cpu.json), and the checkpoints remain in the local ignored run directories.

The [bond-level audit](hnet_smiles/BOND_AUDIT.md) evaluated all 556 validation molecules from the saved TPU boundaries and tested opt-in epoch diagnostics on a three-epoch CPU replay. RDKit graph annotations are confined to evaluation. The replay reproduced the prior CPU validation curve and final checkpoint arrays exactly. Carbonyl grouping became much more frequent across the checkpoints, while whole aromatic rings rarely shared a chunk.

The [independent serialization pilot](hnet_smiles/SERIALIZATION_PILOT.md) finished all 18 CPU runs. Augmentation improved alternate-SMILES BPB across policies. Learned and fixed routing were nearly tied, and the uncompressed Transformer achieved the lowest final BPB. Both compressed variants had higher CPU throughput and lower compiled memory estimates. Colab denied a free TPU allocation; accelerator efficiency and faithful original-H-Net replication remain open.

The [full-dataset original-H-Net run](hnet_smiles/MODAL_SMOKE.md#full-dataset-two-stage-run) completed five epochs on Modal's L40S and verified next-byte gradients separately at both routers. The final validation score was 1.4112 BPB, with realized stage compression of 2.12× and 3.06×. Use the realized position counts when training the fixed-routing control. The checkpoint remains in the Modal Volume and the ignored local artifact directory.

The [seed-17 controls](hnet_smiles/MODAL_SMOKE.md#seed-17-routing-controls) completed on the L40S. Learned routing scored 1.4112 BPB against 1.4545 for fixed routing at matched aggregate positions and 1.4724 for the near-parameter-matched byte Transformer after five epochs. The uncompressed control reached 1.50 BPB in 26.18 seconds, versus 68.75 seconds for learned routing. The held-out test split remains unused. Both control checkpoints are in the Modal Volume and the ignored local artifact directory.

The [ChEMBL 100K equal-time comparison](hnet_smiles/CHEMBL_SCALE.md#observed-results) finished on a single L40S. Fixed and learned H-Net were nearly tied at 20 minutes, 0.9262 and 0.9292 validation BPB with aggregate positions matched within 1%. The uncompressed Transformer had lower validation loss at ten minutes, 0.8872, and degraded to 0.9654 at 20 minutes. The [dataset hashes and byte counts](results/chembl36-nested-manifest.json) identify the nested 100K and 1M files at `chembl36-nested-v1` in the Modal Volume. The 1M manifest has been verified and is ready for a future experiment.
