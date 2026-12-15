"""One L4 worker for the synthetic routing-training preflight."""

import json

import modal


app = modal.App("protein-routing-training-smoke")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu121")
    .add_local_python_source("protein_benchmark")
)


@app.function(image=image, gpu="L4", cpu=(1, 1), memory=(2048, 2048),
              timeout=120, startup_timeout=90, retries=0, max_containers=1)
def run_gpu():
    import torch

    from protein_benchmark.forward_smoke import synthetic_records
    from protein_benchmark.training_smoke import run_smoke

    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    report = run_smoke(synthetic_records(), "cuda")
    return dict(gpu=torch.cuda.get_device_name(), peak_cuda_bytes=torch.cuda.max_memory_allocated(), arms=report)


@app.local_entrypoint()
def main():
    print(json.dumps(run_gpu.remote(), indent=2, sort_keys=True))
