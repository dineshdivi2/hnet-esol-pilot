"""Run Rung 2 (E: Zero-Shot Non-Kinase Pocket Discovery + Test-Time 2x-10x Compression Dial) on L40S."""

import json
from pathlib import Path

import modal

app = modal.App("hnet-mammal-rung2-pocket-dial")
volume = modal.Volume.from_name("hnet-protein-data", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu121")
         .pip_install("tokenizers==0.21.4")
         .add_local_python_source("protein_benchmark"))


@app.function(image=image, gpu="L40S", cpu=4, memory=16384,
              volumes={"/data": volume}, timeout=3600, retries=0, max_containers=1)
def run_gpu():
    import torch
    from protein_benchmark.leap6_bindingdb_generalization import load_bindingdb_kd
    from protein_benchmark.rung1_bindingdb_ood import RUNG1_SEEDS
    from protein_benchmark.rung2_pocket_and_dial import run_rung2
    from protein_benchmark.scale_run import load_swissprot

    torch.set_num_threads(4)
    bdb = load_bindingdb_kd("/data/bindingdb-kd-leap6-cache.json", commit=volume.commit)
    hom_path = Path("/data/bindingdb-kd-homology-audit-v1.json")
    rich_path = Path("/data/bindingdb-test-target-features-v2.json")
    if not hom_path.is_file() or not rich_path.is_file():
        raise FileNotFoundError(f"Missing Rung 1 caches on volume: {hom_path}, {rich_path}")
    homology_audit = json.loads(hom_path.read_text(encoding="utf-8"))
    rich_test_ann = json.loads(rich_path.read_text(encoding="utf-8"))

    sp_groups, _ = load_swissprot("/data/swissprot-25k.tsv")
    sp_train_feats_path = Path("/data/swissprot-25k-train-features-v2.json")
    sp_train_feats = json.loads(sp_train_feats_path.read_text(encoding="utf-8")) if sp_train_feats_path.is_file() else None

    ckpt_dir = Path("/data/checkpoints/rung1-v1")
    rung1_ckpts = dict(
        guided={s: ckpt_dir / f"rung1-pretrained_guided_prot_1x_lig_ood-seed{s}-best.pt" for s in RUNG1_SEEDS},
        uncompressed=ckpt_dir / f"rung1-uncompressed_mammal-seed{RUNG1_SEEDS[0]}-best.pt",
        fixed_5x=ckpt_dir / f"rung1-fixed_uniform_5x-seed{RUNG1_SEEDS[0]}-best.pt",
        heuristic=ckpt_dir / f"rung1-pretrained_heuristic_5x_1x_ood-seed{RUNG1_SEEDS[0]}-best.pt",
    )
    for k, v in rung1_ckpts.items():
        paths = list(v.values()) if isinstance(v, dict) else [v]
        for p in paths:
            if not Path(p).is_file():
                raise FileNotFoundError(f"Missing Rung 1 checkpoint ({k}): {p}")

    leap2_ckpts = {
        "leap2_struct_guided": Path("/data/checkpoints/leap2-v1/leap2-adaptive_struct_guided-seed19-update10000.pt"),
        "leap2_unsupervised": Path("/data/checkpoints/leap2-v1/leap2-adaptive_unsupervised-seed19-update10000.pt"),
    }
    leap2_ckpts = {k: v for k, v in leap2_ckpts.items() if v.is_file()}

    return run_rung2(
        bdb, homology_audit, rich_test_ann, rung1_ckpts, leap2_ckpts, "cuda",
        seeds=RUNG1_SEEDS, batch_size=64,
        sp_train_pairs=sp_groups["train"], sp_train_features=sp_train_feats,
    )


@app.local_entrypoint()
def main(output: str = "results/mammal-rung2-pocket-dial-v1.json"):
    result = run_gpu.remote()
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(dest)

    p1 = result["part1_zero_shot_pocket_discovery"]
    print("\n=== Rung 2 Part 1: Zero-Shot Non-Kinase Binding-Site Discovery (Strict NK) ===")
    aa = p1["aa_propensity_baseline"]["eval"].get("strict_non_kinase")
    if aa:
        print(f"AA-propensity (Swiss-Prot train): p_raw micro_AUROC={aa['signals']['p_raw']['micro_auroc']:.4f} "
              f"p_win3 micro_AUROC={aa['signals']['p_win3']['micro_auroc']:.4f} "
              f"AP_lift={aa['signals']['p_win3']['micro_ap_lift']:.2f}x")
    for zn, zr in p1["zero_shot_swissprot"].items():
        s = zr["strict_non_kinase"]
        print(f"Zero-Shot {zn}: p_win3 micro_AUROC={s['signals']['p_win3']['micro_auroc']:.4f} "
              f"macro_AUROC={s['signals']['p_win3']['macro_auroc']:.4f} "
              f"AP_lift={s['signals']['p_win3']['micro_ap_lift']:.2f}x "
              f"scaffold/site={s['chunk_resolution']['scaffold_to_site_ratio']}")
    s3 = p1["rung1_guided_3seed_summary"]["strict_non_kinase"]
    print(f"Rung 1 Guided (3-seed): p_win3 micro_AUROC={s3['p_win3_micro_auroc']['mean']:.4f}±{s3['p_win3_micro_auroc']['sd']:.4f} "
          f"macro_AUROC={s3['p_win3_macro_auroc']['mean']:.4f}±{s3['p_win3_macro_auroc']['sd']:.4f} "
          f"AP_lift={s3['p_win3_ap_lift']['mean']:.2f}x "
          f"scaffold/site={s3['scaffold_to_site_ratio']['mean']:.2f}x")

    print("\n=== Rung 2 Part 2: Single-Checkpoint Test-Time Compression Dial (3-Seed Mean) ===")
    print("| Dial Point | Prot Comp | Test Mean RMSE | Cold-Prot | Strict NK | SP<30% | ms/batch | Speedup vs 1x | Peak VRAM |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for lbl, d in result["part2_test_time_compression_dial"]["dial_summary"].items():
        nk = f"{d['test_cp_strict_nk_rmse']['mean']:.4f}" if d.get("test_cp_strict_nk_rmse") else "—"
        sp30 = f"{d['test_cp_sp_lt30_rmse']['mean']:.4f}" if d.get("test_cp_sp_lt30_rmse") else "—"
        print(
            f"| {lbl} | {d['test_prot_compression']['mean']:.2f}x | "
            f"{d['test_mean_cold_rmse']['mean']:.4f}±{d['test_mean_cold_rmse']['sd']:.4f} | "
            f"{d['test_cold_prot_rmse']['mean']:.4f} | {nk} | {sp30} | "
            f"{d['ms_per_batch']['mean']:.2f}ms | {d['speedup_vs_uncompressed']:.2f}x | "
            f"{d['peak_mib']['mean']:.0f} MiB |"
        )
