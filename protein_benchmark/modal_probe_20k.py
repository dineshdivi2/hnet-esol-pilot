"""Manual zero-retraining evaluation on the existing Modal volume."""

from pathlib import Path

import modal

app = modal.App("hnet-protein-probe-20k")
volume = modal.Volume.from_name("hnet-protein-data", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu121")
         .pip_install("tokenizers==0.21.4")
         .add_local_python_source("protein_benchmark"))


@app.function(image=image, gpu="L40S", cpu=4, memory=16384,
              volumes={"/data": volume}, timeout=900, retries=0, max_containers=1)
def run_gpu():
    import torch
    from protein_benchmark.probe_20k import annotations, annotated_records, run_probes, validation_records

    torch.set_num_threads(4)
    records = validation_records("/data/swissprot-25k.tsv")
    cache = annotations(records, "/data/swissprot-25k-val-features.json", commit=volume.commit)
    eligible = annotated_records(records, cache["entries"])
    result = run_probes(eligible, "/data/checkpoints/20k-v1", "cuda")
    result.update(validation_proteins=len(records), annotation_release=cache["release"],
                  corpus_sha256=cache["corpus_sha256"], device=torch.cuda.get_device_name(),
                  test_reserved=True)
    return result


@app.local_entrypoint()
def main(output: str = "results/protein-probe-20k-v1.json"):
    from protein_benchmark.probe_20k import atomic_json, print_summary

    result = run_gpu.remote()
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, result)
    print_summary(result)
