# Frozen protein 20K probes — handoff for Neon (2026-12-16)

## Verified training baseline
Run [#14](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49733792220) completed all four arms, 20,000 updates each, seed 19, 6,784,021 parameters, L40S. Corpus: 21,253 train / 2,498 validation / 1,249 reserved test; pinned SHA256 c598223900dea308fa70b509d2e27566a4a6e5128cb6ec02819269f625197ec2. Matched train-mask gate at 3K passed (4.10983 vs 4.18609 - 0.05). Validation unigram 4.18071.

| Arm | Val BPR | No-skip BPR | Compression | Train seconds |
|---|---:|---:|---:|---:|
| Uncompressed | 4.06201 | 4.06739 | 1.00 | 1440.72 |
| Fixed | 4.06476 | 4.07321 | 4.98 | 1377.27 |
| Adaptive | 4.07081 | 4.08401 | 4.98 | 2361.34 |
| BPE | 4.07917 | 4.09774 | 2.58 | 1181.25 |

Raw results: results/protein-scale-25k-v1.json. Modal Volume hnet-protein-data, /data/checkpoints/20k-v1/swissprot-25k-{arm}-seed19-update20000.pt and swissprot-25k-bpe-seed19.tokenizer.json. No adaptive superiority established; single seed, validation only, BPE not compression-matched.

## Probe objective and current implementation
See protein_benchmark/probe_20k.py, modal_probe_20k.py and .github/workflows/protein-probe-20k.yml. No encoder retraining or scale_run.py refactor. Probe A: unmasked fixed/adaptive vs 10 matched-count random draws; residue-weighted chunk lengths by SS and active/binding site, one-to-one boundary matching at tolerance ±2 for SS transitions and domains. Probe B: hook first decoder invocation (decoded_no_skip before decoder_norm), frozen four arms, identical group-disjoint 80/20 target split of SS-annotated validation proteins, linear 256→3 AdamW 15 epochs. Domain-only proteins enter A but not B; contradictory SS residues excluded; coil/other includes residues lacking helix/strand annotations, not necessarily experimentally verified coil.

## Actual failure, not a scientific negative result
CPU synthetic preflight [#1](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49760142046) passed, but every synthetic SS-eligible protein contains both helix and strand; this does not stress rare-class grouping.
GPU [#3](https://github.com/dineshdivi2/hnet-esol-pilot/actions/runs/49765830049/job/153312494045), request ec1f7376a26c8714ae7ded9cb4596a1e84349468, failed at 09:39:20 UTC on Dec 16. Log confirms corpus split and stack: run_gpu -> run_probes line 329 -> linear_probe line 282 -> ValueError("Probe split lacks a secondary-structure class"). This is after frozen feature extraction for the first arm, before linear head training; no Frozen arm output, no completed A/B metrics or results/protein-probe-20k-v1.json. Modal app https://modal.com/apps/dineshdivi377/main/ap-Plt0mEsvZ5L1AQYajUFt9M.
Annotation cache /data/swissprot-25k-val-features.json is written atomically and volume.commit() called before probing on cache miss. Reaching linear_probe indicates annotation stage returned, but actual volume contents and class counts were not independently inspected. No evidence yet of WHICH class or split is missing, nor whether feasible group-disjoint three-class splitting exists.

## Diagnosis and decisions for Neon
Current probe_split shuffles primary group keys with seed 19 and selects prefix nearest 20% of eligible proteins, ignoring per-class counts. linear_probe rejects either split if any class has zero residues after conflicting-label exclusion. Class-aware group splitting is a plausible fix only if feasible; it is not yet verified. First inspect cached annotation type counts, exact location/coordinate acceptance, conflicts, eligible protein counts and per-class residue counts/group support. Check UniProt feature parsing and coverage, not just the splitter. A necessary condition is each class occurs in at least two groups; not sufficient for simultaneous coverage under ratio constraints. If class-aware split is feasible, select deterministically using labels/counts only, preserve group isolation and use identical partitions for all arms. Report achieved balance, support and deviation from 80/20. If infeasible, report explicitly; do not fake labels, leak groups, or touch test. Consider allowing independent boundary audit to persist even if classifier is unavailable. Add synthetic adversarial rare-class/group test (including infeasible case), and validate real class coverage before loading GPU checkpoints. Missing secondary-structure annotations are not proven coil, and unmasked inputs differ from masked pretraining; interpret accordingly.
 
## Constraints / next action
Await Neon review before implementing the fix. No rerun, no GPU request, no training changes in this handoff. CPU-only diagnostics or synthetic preflight preferred; do not fetch UniProt in sandbox. Existing request mechanism requires explicit change to .github/experiment-requests/protein-probe-20k.json to launch GPU; ordinary probe code pushes run CPU preflight only. Preserve test reservation and existing checkpoints.
