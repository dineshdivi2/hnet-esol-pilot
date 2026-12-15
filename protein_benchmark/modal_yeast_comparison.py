"""Run the audited yeast comparison on one bounded Modal worker."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from .modal_training_smoke import image


app = modal.App("protein-routing-yeast-comparison")


@app.function(image=image, gpu="L4", cpu=(1, 1), memory=(4096, 4096),
              timeout=600, startup_timeout=90, retries=0, max_containers=1)
def compare_gpu(manifest, audit):
    import torch

    from protein_benchmark.yeast_comparison import compare

    torch.set_num_threads(1)
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        (directory / "manifest.tsv").write_bytes(manifest)
        (directory / "audit.json").write_bytes(audit)
        return compare(directory, "cuda", epochs=3, seeds=(19, 29, 31))


@app.local_entrypoint()
def main(manifest_dir: str, output: str):
    directory = Path(manifest_dir)
    report = compare_gpu.remote((directory / "manifest.tsv").read_bytes(), (directory / "audit.json").read_bytes())
    Path(output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
