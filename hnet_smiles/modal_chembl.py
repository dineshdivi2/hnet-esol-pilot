"""Prepare ChEMBL 36 in a bounded Modal CPU job."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen

import modal

ROOT = Path(__file__).resolve().parents[1]
RUNS = "/runs"
SOURCE = "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_36/chembl_36_chemreps.txt.gz"
SOURCE_BYTES = 286873029
DATASET = "chembl36-nested-v1"
app = modal.App("original-hnet-chembl")
volume = modal.Volume.from_name("original-hnet-smiles-smoke", create_if_missing=True)
cpu_image = (modal.Image.debian_slim(python_version="3.11")
             .pip_install("rdkit==2026.9.2")
             .add_local_file(ROOT / "hnet_smiles/chembl.py", "/opt/chembl.py", copy=True))


@app.function(image=cpu_image, cpu=(8, 8), memory=(8192, 8192),
              timeout=2700, retries=0, max_containers=1, scaledown_window=2,
              volumes={str(RUNS): volume})
def prepare():
    directory = Path(RUNS) / DATASET
    if (directory / "metadata.json").exists():
        return json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    directory.mkdir(exist_ok=True)
    source = Path("/tmp/chembl_36_chemreps.txt.gz")
    print("Downloading the ChEMBL 36 chemical-representations file", flush=True)
    with urlopen(SOURCE, timeout=90) as response, source.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    if source.stat().st_size != SOURCE_BYTES:
        raise RuntimeError("ChEMBL download size differs from the published archive.")
    print(f"Downloaded {source.stat().st_size:,} bytes", flush=True)
    subprocess.run([sys.executable, "-u", "/opt/chembl.py", "--source", str(source),
                    "--output", str(directory), "--workers", "8"], check=True)
    metadata = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    metadata.pop("splits")
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return metadata


@app.local_entrypoint()
def main():
    print(json.dumps(prepare.remote(), indent=2))
