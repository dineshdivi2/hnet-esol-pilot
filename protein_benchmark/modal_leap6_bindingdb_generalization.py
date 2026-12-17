"""Run Leap 6 (BindingDB Kd non-kinase generalization + strict <30% BLOSUM62 audit + pocket audit) on L40S."""

import json
from pathlib import Path

import modal

app = modal.App("hnet-mammal-leap6-bindingdb")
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
    from protein_benchmark.leap4_mammal_transfer import fetch_kiba_val_kinase_features
    from protein_benchmark.leap6_bindingdb_generalization import (
        build_bindingdb_splits,
        load_bindingdb_kd,
        run_leap6,
    )
    from protein_benchmark.scale_run import ALPHABET, YEAST_ALPHABET, load_swissprot

    torch.set_num_threads(4)
    bdb = load_bindingdb_kd("/data/bindingdb-kd-leap6-cache.json", commit=volume.commit)
    kiba = load_kiba("/data/kiba-leap3-cache.json", commit=volume.commit)
    sp_groups, _ = load_swissprot("/data/swissprot-25k.tsv")
    alpha_to_aa = str.maketrans(ALPHABET, YEAST_ALPHABET)
    sp_train_seqs = [seq.translate(alpha_to_aa) for _, seq in sp_groups["train"]]
    kiba_kinase_seqs = list(kiba["proteins"].values())

    _, _, test_pids, _, _, _, _ = build_bindingdb_splits(bdb, seed=19)
    # Fetch UniProt active/binding-site & domain annotations for BindingDB test targets (politeness via batches of 40).
    test_target_feats = fetch_kiba_val_kinase_features(
        {pid: bdb["proteins"][pid] for pid in test_pids},
        "/data/bindingdb-test-target-features.json", commit=volume.commit,
    )

    checkpoints = {
        "pretrained_heuristic_5x_1x": "/data/checkpoints/leap1-v1/leap1-fixed_ms_plain-seed19-update10000.pt",
        "pretrained_guided_prot_1x_lig": "/data/checkpoints/leap2-v1/leap2-adaptive_struct_guided-seed19-update10000.pt",
    }
    for name, path in checkpoints.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing pretrained checkpoint for {name}: {path}")

    try:
        result = run_leap6(
            bdb, checkpoints, "cuda", seeds=(19, 29, 31), epochs=12, batch_size=64, eval_every=2,
            swissprot_train_seqs=sp_train_seqs, kiba_kinase_seqs=kiba_kinase_seqs,
            test_target_features=test_target_feats, checkpoint_dir="/data/checkpoints/leap6-v1",
            checkpoint_commit=volume.commit,
        )
        result["test_target_annotation_meta"] = {
            k: test_target_feats[k] for k in ("release", "matched_val_kinases", "total_val_kinases")
        }
        return result
    finally:
        volume.commit()


@app.local_entrypoint()
def main(output: str = "results/mammal-leap6-bindingdb-kd-v1.json"):
    result = run_gpu.remote()
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(dest)
    print("\n=== Leap 6: BindingDB Kd Non-Kinase Generalization Summary ===")
    print("| Arm | Test Mean RMSE | Cold-Drug | Cold-Prot | Cold-Both | Non-Kinase CP | SP<30% CP | NK+SP<30% CP | Prot/Lig |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for arm, s in result["summary"].items():
        def ms(k):
            if k not in s:
                return "—"
            return f"{s[k]['mean']:.4f}±{s[k]['sd']:.4f}" if s["n_seeds"] > 1 else f"{s[k]['mean']:.4f}"
        print(
            f"| {arm} | {ms('test_mean_cold_rmse')} | {ms('test_cold_drug_rmse')} | "
            f"{ms('test_cold_prot_rmse')} | {ms('test_cold_both_rmse')} | "
            f"{ms('test_cp_non_kinase_rmse')} | {ms('test_cp_sp_lt30_rmse')} | "
            f"{ms('test_cp_non_kinase_sp_lt30_rmse')} | "
            f"{s['prot_compression']['mean']:.2f}x/{s['lig_compression']['mean']:.2f}x |"
        )
