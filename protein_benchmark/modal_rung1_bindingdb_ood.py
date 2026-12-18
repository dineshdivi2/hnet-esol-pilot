"""Run Rung 1 (A: Paper-Lock BindingDB Kd — cov80/UniProt Non-Kinase Filter, 3-Seed Baselines & OOD Transfer) on L40S."""

import json
from pathlib import Path

import modal

app = modal.App("hnet-mammal-rung1-bindingdb-ood")
volume = modal.Volume.from_name("hnet-protein-data", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu121")
         .pip_install("tokenizers==0.21.4", "parasail==1.3.4")
         .add_local_python_source("protein_benchmark"))


@app.function(image=image, gpu="L40S", cpu=4, memory=16384,
              volumes={"/data": volume}, timeout=14400, retries=0, max_containers=1)
def run_gpu():
    import torch
    from protein_benchmark.leap3_mammal_dti import load_kiba
    from protein_benchmark.leap6_bindingdb_generalization import (
        build_bindingdb_splits,
        load_bindingdb_kd,
    )
    from protein_benchmark.rung1_bindingdb_ood import (
        RUNG1_SEEDS,
        cached_bindingdb_homology_audit,
        fetch_bindingdb_target_annotations_rich,
        run_rung1,
    )
    from protein_benchmark.scale_run import ALPHABET, YEAST_ALPHABET, load_swissprot

    torch.set_num_threads(4)
    bdb = load_bindingdb_kd("/data/bindingdb-kd-leap6-cache.json", commit=volume.commit)
    kiba = load_kiba("/data/kiba-leap3-cache.json", commit=volume.commit)
    sp_groups, _ = load_swissprot("/data/swissprot-25k.tsv")
    alpha_to_aa = str.maketrans(ALPHABET, YEAST_ALPHABET)
    sp_train_seqs = [seq.translate(alpha_to_aa) for _, seq in sp_groups["train"]]
    kiba_kinase_seqs = list(kiba["proteins"].values())

    _, _, test_pids, val_pids, _, _, _ = build_bindingdb_splits(bdb, seed=19)
    val_prot_dict = {pid: bdb["proteins"][pid] for pid in val_pids}
    test_prot_dict = {pid: bdb["proteins"][pid] for pid in test_pids}

    homology_audit = cached_bindingdb_homology_audit(
        val_prot_dict, test_prot_dict, sp_train_seqs, kiba_kinase_seqs,
        cache_path="/data/bindingdb-kd-homology-audit-v1.json", commit=volume.commit,
    )
    rich_test_ann = fetch_bindingdb_target_annotations_rich(
        test_prot_dict, cache_path="/data/bindingdb-test-target-features-v2.json", commit=volume.commit,
    )

    checkpoints = {
        "pretrained_heuristic_5x_1x_ood": "/data/checkpoints/leap1-v1/leap1-fixed_ms_plain-seed19-update10000.pt",
        "pretrained_guided_prot_1x_lig_ood": "/data/checkpoints/leap2-v1/leap2-adaptive_struct_guided-seed19-update10000.pt",
    }
    for name, path in checkpoints.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing pretrained checkpoint for {name}: {path}")

    try:
        result = run_rung1(
            bdb, checkpoints, "cuda", seeds=RUNG1_SEEDS, batch_size=64,
            homology_audit=homology_audit, rich_test_annotations=rich_test_ann,
            checkpoint_dir="/data/checkpoints/rung1-v1", checkpoint_commit=volume.commit,
            scratch_epochs=8,
        )
        result["rich_annotation_meta"] = {
            k: rich_test_ann[k] for k in (
                "release", "matched_targets", "total_targets",
                "uniprot_non_kinase_count", "uniprot_kinase_count",
            )
        }
        return result
    finally:
        volume.commit()


@app.local_entrypoint()
def main(output: str = "results/mammal-rung1-bindingdb-ood-v1.json"):
    result = run_gpu.remote()
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(dest)
    print("\n=== Rung 1 (A): BindingDB Kd cov80/UniProt Non-Kinase + 3-Seed + OOD Transfer Summary ===")
    print(f"Selected OOD Recipe (Val-Only): {result['selected_recipe_name']}")
    print("| Arm | Test Mean | Cold-Drug | Cold-Prot | Cold-Both | Strict NK CP | SP<30% CP | NK+SP<30% CP | Prot/Lig |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for arm, s in result["summary"].items():
        def ms(k):
            if k not in s:
                return "—"
            return f"{s[k]['mean']:.4f}±{s[k]['sd']:.4f}" if s["n_seeds"] > 1 else f"{s[k]['mean']:.4f}"
        print(
            f"| {arm} | {ms('test_mean_cold_rmse')} | {ms('test_cold_drug_rmse')} | "
            f"{ms('test_cold_prot_rmse')} | {ms('test_cold_both_rmse')} | "
            f"{ms('test_cp_strict_non_kinase_rmse')} | {ms('test_cp_sp_lt30_rmse')} | "
            f"{ms('test_cp_strict_nk_sp_lt30_rmse')} | "
            f"{s['prot_compression']['mean']:.2f}x/{s['lig_compression']['mean']:.2f}x |"
        )
