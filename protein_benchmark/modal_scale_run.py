"""Run the bounded 25K Swiss-Prot comparison on one Modal L40S worker."""

import json
from pathlib import Path

import modal


app = modal.App("hnet-swissprot-25k")
volume = modal.Volume.from_name("hnet-protein-data", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu121")
         .pip_install("tokenizers==0.21.4")
         .add_local_python_source("protein_benchmark"))


@app.function(image=image, gpu="L40S", cpu=4, memory=16384,
              volumes={"/data": volume}, timeout=21600, retries=0, max_containers=1)
def run_gpu():
    import torch

    from protein_benchmark.scale_run import load_swissprot, run_comparison

    torch.set_num_threads(4)
    groups, metadata = load_swissprot("/data/swissprot-25k.tsv")
    volume.commit()
    try:
        return run_comparison(groups, "cuda", seeds=(19,), updates=20000,
                              batch_size=32, eval_every=1000, sanity_gate=True,
                              metadata=metadata, checkpoint_dir="/data/checkpoints/20k-v1",
                              warmup_updates=500, checkpoint_every=5000, checkpoint_commit=volume.commit)
    finally:
        # Preserve completed arms even if a later arm raises an exception.
        volume.commit()


@app.local_entrypoint()
def main(output: str = "results/protein-scale-25k-v1.json"):
    results = run_gpu.remote()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("| Arm | Train BPR | Val BPR | No-skip BPR | Compression | Train seconds | Peak MiB |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(f"| Unigram | — | {results['arm0']:.5f} | {results['arm0']:.5f} | — | — | — |")
    for row in results["results"]:
        final = row["readings"][-1]
        peak = row["peak_cuda_bytes"] / 2**20
        print(f"| {row['arm']} | {final['train_bpr']:.5f} | {final['with_skip']:.5f} | "
              f"{final['no_skip']:.5f} | {final['compression']:.2f}x | "
              f"{final['train_seconds']:.2f} | {peak:.2f} |")
