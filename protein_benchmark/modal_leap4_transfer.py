"""Run Leap 4 (Pretrained Swiss-Prot H-Net -> Mini-MAMMAL-HNet KIBA DTI, 3 seeds + ATP-pocket audit) on L40S."""

import json
from pathlib import Path

import modal

app = modal.App("hnet-mammal-leap4-transfer")
volume = modal.Volume.from_name("hnet-protein-data", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu121")
         .pip_install("tokenizers==0.21.4")
         .add_local_python_source("protein_benchmark"))


@app.function(image=image, gpu="L40S", cpu=4, memory=16384,
              volumes={"/data": volume}, timeout=14400, retries=0, max_containers=1)
def run_gpu():
    import torch
    from protein_benchmark.leap3_mammal_dti import build_cold_splits, load_kiba
    from protein_benchmark.leap4_mammal_transfer import fetch_kiba_val_kinase_features, run_leap4
    from protein_benchmark.scale_run import ALPHABET, YEAST_ALPHABET, load_swissprot

    torch.set_num_threads(4)
    kiba = load_kiba("/data/kiba-leap3-cache.json", commit=volume.commit)
    sp_groups, _ = load_swissprot("/data/swissprot-25k.tsv")
    alpha_to_aa = str.maketrans(ALPHABET, YEAST_ALPHABET)
    sp_train_accs = {acc for acc, _ in sp_groups["train"]}
    sp_train_seqs = {seq.translate(alpha_to_aa) for _, seq in sp_groups["train"]}

    splits, _, _ = build_cold_splits(kiba, seed=19)
    val_pids = sorted({pid for _, pid, _ in splits["val_cold_protein"]} | {pid for _, pid, _ in splits["val_cold_both"]})
    val_prot_dict = {pid: kiba["proteins"][pid] for pid in val_pids}
    kinase_features = fetch_kiba_val_kinase_features(
        val_prot_dict, "/data/kiba-val-kinase-features.json", commit=volume.commit
    )

    checkpoints = {
        "pretrained_heuristic_5x_1x": "/data/checkpoints/leap1-v1/leap1-fixed_ms_plain-seed19-update10000.pt",
        "pretrained_unsup_mammal_hnet": "/data/checkpoints/leap2-v1/leap2-adaptive_unsupervised-seed19-update10000.pt",
        "pretrained_guided_mammal_hnet": "/data/checkpoints/leap2-v1/leap2-adaptive_struct_guided-seed19-update10000.pt",
    }
    for name, path in checkpoints.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing pretrained Swiss-Prot checkpoint for {name}: {path}")

    try:
        result = run_leap4(
            kiba, checkpoints, "cuda", seeds=(19, 29, 31), epochs=10, batch_size=64, eval_every=2,
            swissprot_train_accs=sp_train_accs, swissprot_train_seqs=sp_train_seqs,
            kinase_features=kinase_features, checkpoint_dir="/data/checkpoints/leap4-v1",
            checkpoint_commit=volume.commit,
        )
        result["kinase_annotation_meta"] = {
            k: kinase_features[k] for k in ("release", "matched_val_kinases", "total_val_kinases")
        }
        return result
    finally:
        volume.commit()


@app.local_entrypoint()
def main(output: str = "results/mammal-leap4-transfer-3seed-v1.json"):
    result = run_gpu.remote()
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(dest)
    print("\n=== Leap 4: 3-Seed Summary (mean ± SD) ===")
    print("| Arm | Mean Cold RMSE | Cold-Drug RMSE | Cold-Prot RMSE | Cold-Both RMSE | Prot Comp | Lig Comp |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for arm, s in result["summary"].items():
        def ms(k):
            return f"{s[k]['mean']:.4f}±{s[k]['sd']:.4f}"
        print(
            f"| {arm} | {ms('mean_cold_rmse')} | {ms('cold_drug_rmse')} | "
            f"{ms('cold_prot_rmse')} | {ms('cold_both_rmse')} | "
            f"{s['prot_compression']['mean']:.2f}x | {s['lig_compression']['mean']:.2f}x |"
        )
