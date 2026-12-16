"""Run Leap 2 (training-only structure-guided H-Net, tol0/1/2 Probe A, Probe B, ProteinGym DMS, stability) on L40S."""

import json
from pathlib import Path

import modal

app = modal.App("hnet-protein-leap2")
volume = modal.Volume.from_name("hnet-protein-data", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu121")
         .pip_install("tokenizers==0.21.4")
         .add_local_python_source("protein_benchmark"))


@app.function(image=image, gpu="L40S", cpu=4, memory=16384,
              volumes={"/data": volume}, timeout=10800, retries=0, max_containers=1)
def run_gpu():
    import torch
    from protein_benchmark.leap2_run import compact_train_annotations, fetch_proteingym_assays, run_leap2
    from protein_benchmark.probe_20k import annotations, annotated_records, validation_records
    from protein_benchmark.scale_run import ALPHABET, YEAST_ALPHABET, load_swissprot

    torch.set_num_threads(4)
    groups, metadata = load_swissprot("/data/swissprot-25k.tsv")
    val_records = validation_records("/data/swissprot-25k.tsv")
    val_cache = annotations(val_records, "/data/swissprot-25k-val-features-v2.json", commit=volume.commit)
    labeled_val = annotated_records(val_records, val_cache["entries"])

    train_cache = compact_train_annotations(
        groups["train"], "/data/swissprot-25k-train-features-v2.json", commit=volume.commit
    )
    alpha_to_aa = str.maketrans(ALPHABET, YEAST_ALPHABET)
    train_seqs_aa = {seq.translate(alpha_to_aa) for _, seq in groups["train"]}
    pg_payload = fetch_proteingym_assays(
        "/data/proteingym-leap2-cache.json", train_seqs_aa, max_assays=8, commit=volume.commit
    )
    print(f"Loaded {pg_payload['count']} ProteinGym assays (errors={len(pg_payload.get('errors', []))})", flush=True)

    try:
        result = run_leap2(
            groups, labeled_val, train_cache["entries"], "cuda",
            updates=10000, seed=19, batch_size=32, eval_every=1000, warmup_updates=500,
            checkpoint_dir="/data/checkpoints/leap2-v1", checkpoint_commit=volume.commit,
            leap0_dir="/data/checkpoints/20k-v1", leap1_dir="/data/checkpoints/leap1-v1",
            proteingym_assays=pg_payload.get("assays", []), metadata=metadata,
        )
        result["train_annotation_summary"] = {
            k: train_cache[k] for k in ("release", "annotated_count", "ss_count")
        }
        result["proteingym_meta"] = dict(count=pg_payload["count"], errors=pg_payload.get("errors", []))
        return result
    finally:
        volume.commit()


@app.local_entrypoint()
def main(output: str = "results/protein-leap2-v1.json"):
    result = run_gpu.remote()
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(dest)
    print("\n=== Leap 2 Summary ===")
    for row in result["results"]:
        fin = row["readings"][-1]
        print(f"  {row['arm']}: val={fin['with_skip']:.5f} noskip={fin['no_skip']:.5f} comp={fin['compression']:.3f}x t={fin['train_seconds']:.1f}s")
    print("\nProbe B SS3 (no_skip / with_skip):")
    for arm, ns in result["probe_b_no_skip"].items():
        ws = result["probe_b_with_skip"][arm]
        print(f"  {arm}: no_skip={ns['macro_f1']:.4f} | with_skip={ws['macro_f1']:.4f}")
    print("\nProbe A SS Boundary F1 (tol0 / tol1 / tol2):")
    for arm, pa in result["probe_a"].items():
        bt = pa["boundaries_by_tolerance"]
        print(f"  {arm}: tol0={bt['tol_0']['secondary_structure']['f1']:.4f} "
              f"tol1={bt['tol_1']['secondary_structure']['f1']:.4f} "
              f"tol2={bt['tol_2']['secondary_structure']['f1']:.4f}")
    print("\nProteinGym Zero-Shot Mean Spearman (with_skip / no_skip):")
    for arm, pg in result["proteingym"].items():
        print(f"  {arm}: ws={pg['mean_spearman_with_skip']} ns={pg['mean_spearman_no_skip']}")
    print("\n1-AA Mutation Distant Boundary Stability (Jaccard / flip rate):")
    for arm, st in result["mutation_boundary_stability"].items():
        print(f"  {arm}: J={st['distant_boundary_jaccard']:.4f} flip={st['distant_cut_flip_rate']:.5f}")
