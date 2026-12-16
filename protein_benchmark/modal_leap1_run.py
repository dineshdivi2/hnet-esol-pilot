"""Run Leap 1 (multi-scale + hashed n-gram local encoder & vectorized global-budget routing) on Modal L40S."""

import json
from pathlib import Path

import modal

app = modal.App("hnet-protein-leap1")
volume = modal.Volume.from_name("hnet-protein-data", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu121")
         .pip_install("tokenizers==0.21.4")
         .add_local_python_source("protein_benchmark"))


@app.function(image=image, gpu="L40S", cpu=4, memory=16384,
              volumes={"/data": volume}, timeout=14400, retries=0, max_containers=1)
def run_gpu():
    import torch
    from protein_benchmark.leap1_run import run_leap1
    from protein_benchmark.probe_20k import annotations, annotated_records, validation_records
    from protein_benchmark.scale_run import load_swissprot

    torch.set_num_threads(4)
    groups, metadata = load_swissprot("/data/swissprot-25k.tsv")
    val_records = validation_records("/data/swissprot-25k.tsv")
    cache = annotations(val_records, "/data/swissprot-25k-val-features-v2.json", commit=volume.commit)
    labeled_val = annotated_records(val_records, cache["entries"])
    try:
        result = run_leap1(
            groups, "cuda", updates=10000, seed=19, batch_size=32, eval_every=1000,
            warmup_updates=500, metadata=metadata, checkpoint_dir="/data/checkpoints/leap1-v1",
            checkpoint_commit=volume.commit, labeled_val=labeled_val,
        )
        result["annotation_release"] = cache["release"]
        return result
    finally:
        volume.commit()


@app.local_entrypoint()
def main(output: str = "results/protein-leap1-v1.json"):
    result = run_gpu.remote()
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(dest)
    print("| Arm | Val BPR | No-skip BPR | Comp | Span std/max | Train s | Peak MiB | SS3 No-skip F1 | SS3 With-skip F1 | SS Bnd F1 |")
    print("| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in result["results"]:
        arm = row["arm"]
        fin = row["readings"][-1]
        peak = row["peak_cuda_bytes"] / 2**20
        f1_ns = result["probe_b_no_skip"][arm]["macro_f1"]
        f1_ws = result["probe_b_with_skip"][arm]["macro_f1"]
        ss_f1 = result["probe_a"][arm]["boundaries"]["secondary_structure"]["f1"]
        print(
            f"| {arm} | {fin['with_skip']:.5f} | {fin['no_skip']:.5f} | {fin['compression']:.2f}x | "
            f"{fin['span_std']:.2f}/{fin['span_max']} | {fin['train_seconds']:.1f} | {peak:.1f} | "
            f"{f1_ns:.4f} | {f1_ws:.4f} | {ss_f1:.4f} |"
        )
