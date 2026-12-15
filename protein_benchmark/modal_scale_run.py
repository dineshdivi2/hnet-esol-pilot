"""Launch the bounded, audited housekeeping comparison on one Modal worker."""

import json
import os
from pathlib import Path

import modal


app = modal.App("hnet-audited-span-comparison")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu121")
         .pip_install("tokenizers==0.21.4")
         .add_local_python_source("protein_benchmark"))


@app.function(image=image, gpu="L4", cpu=(1, 1), memory=(4096, 4096),
              timeout=900, startup_timeout=90, retries=0, max_containers=1)
def run_gpu(manifest):
    import torch

    from protein_benchmark.scale_run import run_audited

    torch.set_num_threads(1)
    return run_audited(manifest, "cuda")


@app.local_entrypoint()
def main(output: str):
    directory = Path(os.environ.get("HNET_AUDITED_CORPUS") or os.environ["HNET_AUDITED_YEAST"])
    results = run_gpu.remote((directory / "manifest.tsv").read_bytes())
    Path(output).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
