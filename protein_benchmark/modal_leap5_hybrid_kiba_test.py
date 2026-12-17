"""Run Leap 5 (Hybrid ~5x Adaptive Protein + 1.0x Ligand KIBA 3-seed + ONE-TIME Locked Test Unlock + BLOSUM62 audit) on L40S."""

import json
from pathlib import Path

import modal

app = modal.App("hnet-mammal-leap5-hybrid-test")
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
    from protein_benchmark.leap5_hybrid_kiba_test import build_full_kiba_splits, run_leap5
    from protein_benchmark.scale_run import ALPHABET, YEAST_ALPHABET, load_swissprot

    torch.set_num_threads(4)
    kiba = load_kiba("/data/kiba-leap3-cache.json", commit=volume.commit)
    sp_groups, _ = load_swissprot("/data/swissprot-25k.tsv")
    alpha_to_aa = str.maketrans(ALPHABET, YEAST_ALPHABET)
    sp_train_seqs = [seq.translate(alpha_to_aa) for _, seq in sp_groups["train"]]

    splits, _, test_pids, _, _, _ = build_full_kiba_splits(kiba, seed=19)
    val_pids = sorted({pid for _, pid, _ in splits["val_cold_protein"]} | {pid for _, pid, _ in splits["val_cold_both"]})
    val_kin = fetch_kiba_val_kinase_features(
        {pid: kiba["proteins"][pid] for pid in val_pids},
        "/data/kiba-val-kinase-features.json", commit=volume.commit,
    )
    test_kin = fetch_kiba_val_kinase_features(
        {pid: kiba["proteins"][pid] for pid in test_pids},
        "/data/kiba-test-kinase-features.json", commit=volume.commit,
    )

    checkpoints = {
        "pretrained_heuristic_5x_1x": "/data/checkpoints/leap1-v1/leap1-fixed_ms_plain-seed19-update10000.pt",
        "pretrained_unsup_prot_1x_lig": "/data/checkpoints/leap2-v1/leap2-adaptive_unsupervised-seed19-update10000.pt",
        "pretrained_guided_prot_1x_lig": "/data/checkpoints/leap2-v1/leap2-adaptive_struct_guided-seed19-update10000.pt",
    }
    for name, path in checkpoints.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing pretrained Swiss-Prot checkpoint for {name}: {path}")

    try:
        result = run_leap5(
            kiba, checkpoints, "cuda", seeds=(19, 29, 31), epochs=10, batch_size=64, eval_every=2,
            swissprot_train_seqs=sp_train_seqs, val_kinase_features=val_kin, test_kinase_features=test_kin,
            leap3_dir="/data/checkpoints/leap3-v1", checkpoint_dir="/data/checkpoints/leap5-v1",
            checkpoint_commit=volume.commit,
        )
        result["test_kinase_annotation_meta"] = {
            k: test_kin[k] for k in ("release", "matched_val_kinases", "total_val_kinases")
        }
        return result
    finally:
        volume.commit()


@app.local_entrypoint()
def main(output: str = "results/mammal-leap5-hybrid-kiba-test-v1.json"):
    result = run_gpu.remote()
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(dest)
    print("\n=== Leap 5: 3-Seed Validation & LOCKED KIBA Test Summary ===")
    print("| Arm | Val Mean RMSE | Test Mean RMSE | Test Cold-Drug | Test Cold-Prot | Test Cold-Both | Prot/Lig Comp |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for arm, s in result["summary"].items():
        def ms(k):
            return f"{s[k]['mean']:.4f}±{s[k]['sd']:.4f}"
        print(
            f"| {arm} | {ms('val_mean_cold_rmse')} | {ms('test_mean_cold_rmse')} | "
            f"{ms('test_cold_drug_rmse')} | {ms('test_cold_prot_rmse')} | {ms('test_cold_both_rmse')} | "
            f"{s['prot_compression']['mean']:.2f}x/{s['lig_compression']['mean']:.2f}x |"
        )
    print("\nLeap 3 From-Scratch Locked Test Baselines (seed 19):")
    for arm, lt in result.get("leap3_locked_test", {}).items():
        print(
            f"  {arm:24s} test_mean={lt['test_mean_cold_rmse']:.4f} "
            f"(d={lt['test_cold_drug']['rmse']:.4f}, p={lt['test_cold_protein']['rmse']:.4f}, b={lt['test_cold_both']['rmse']:.4f})"
        )
