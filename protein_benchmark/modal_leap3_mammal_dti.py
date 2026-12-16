"""Run Leap 3 (Mini-MAMMAL-HNet unified [PROTEIN] <SEP> [LIGAND] KIBA cold-split DTI) on Modal L40S."""

import json
from pathlib import Path

import modal

app = modal.App("hnet-mammal-leap3-dti")
volume = modal.Volume.from_name("hnet-protein-data", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu121")
         .pip_install("tokenizers==0.21.4")
         .add_local_python_source("protein_benchmark"))


@app.function(image=image, gpu="L40S", cpu=4, memory=16384,
              volumes={"/data": volume}, timeout=10800, retries=0, max_containers=1)
def run_gpu():
    import torch
    from protein_benchmark.leap3_mammal_dti import load_kiba, run_leap3

    torch.set_num_threads(4)
    kiba = load_kiba("/data/kiba-leap3-cache.json", commit=volume.commit)
    try:
        return run_leap3(
            kiba, "cuda", epochs=10, batch_size=32, seed=19, eval_every=2,
            checkpoint_dir="/data/checkpoints/leap3-v1", checkpoint_commit=volume.commit,
        )
    finally:
        volume.commit()


@app.local_entrypoint()
def main(output: str = "results/mammal-leap3-kiba-v1.json"):
    result = run_gpu.remote()
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(dest)
    print("\n| Arm | Cold-Drug RMSE/CI | Cold-Prot RMSE/CI | Cold-Both RMSE/CI | Prot Comp | Lig Comp | Train s | Peak MiB |")
    print("| --- | --- | --- | --- | ---: | ---: | ---: | ---: |")
    for r in result["results"]:
        b = r["best"]
        cd, cp, cb = b["val_cold_drug"], b["val_cold_protein"], b["val_cold_both"]
        pk = r["peak_cuda_bytes"] / 2**20
        print(
            f"| {r['arm']} | {cd['rmse']:.4f}/{cd['ci']:.4f} | {cp['rmse']:.4f}/{cp['ci']:.4f} | "
            f"{cb['rmse']:.4f}/{cb['ci']:.4f} | {cd['protein_compression']:.2f}x | {cd['ligand_compression']:.2f}x | "
            f"{r['total_train_seconds']:.1f} | {pk:.1f} |"
        )
