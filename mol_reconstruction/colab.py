"""Build a self-contained Colab notebook from the reviewed repository sources."""

import base64
import io
import json
import textwrap
import zipfile
from pathlib import Path


def build(root):
    sources = (
        "profile_entities.py", "mol_reconstruction/__init__.py", "mol_reconstruction/data.py",
        "mol_reconstruction/model.py", "mol_reconstruction/evaluation.py", "mol_reconstruction/train.py",
        "tests/test_reconstruction.py",
    )
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sources:
            info = zipfile.ZipInfo(name, (2000, 1, 1, 0, 0, 0))
            archive.writestr(info, (root / name).read_bytes().replace(b"\r\n", b"\n"), zipfile.ZIP_DEFLATED)
    encoded = base64.b64encode(bundle.getvalue()).decode("ascii")
    encoded_lines = "\n".join(f'    "{line}"' for line in textwrap.wrap(encoded, 100))
    cells = []

    def add(kind, source):
        cell = {"cell_type": kind, "id": f"reconstruction-{len(cells)}", "metadata": {},
                "source": source.strip().splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """
# Masked molecular graph reconstruction

This notebook compares uncompressed atoms, deterministic structural grouping, and adaptive grouping. The task is **constrained masked reconstruction**. Atom positions and the set of queried pairs are given. The model predicts masked atom features and bond classes on public ESOL, FreeSolv, and Lipophilicity structures. Property labels are unused.

For GPU timing select **Runtime > Change runtime type > T4 GPU** where available. The notebook includes its source and fetches only the three public datasets. It can also run on CPU.
""")
    add("code", "%pip -q install rdkit==2026.9.2 selfies==2.2.0")
    add("code", """
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import torch
from IPython.display import Image, display

SOURCE = Path('/content/molecular-reconstruction-src')
SOURCE.mkdir(exist_ok=True)
ARCHIVE = (
""" + encoded_lines + """
)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(ARCHIVE))) as source_archive:
    source_archive.extractall(SOURCE)
os.chdir(SOURCE)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(torch.cuda.get_device_name() if DEVICE == 'cuda' else 'CPU')

def command(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True)
""")
    add("code", """
# Smoke test the selected accelerator and the checked-in CPU unit tests.
command('-m', 'unittest', 'discover', '-s', 'tests', '-v')
command('-m', 'mol_reconstruction.train', '--device', DEVICE,
        '--output', '/content/reconstruction-smoke', '--epochs', 1,
        '--width', 24, '--limits', 48, 16, 16)
""")
    add("markdown", """
## Train and resume

The main run saves its manifest, sample selection, latest and best weights, optimizer state, epoch history, and images. To resume in a new session, upload your saved run archive in the optional cell below. Keep the same options and set `EPOCHS` to the desired total. A completed epoch is the resume point.
""")
    add("code", """
DRIVE_RUN_NAME = None  # Optional example: 'molecular-reconstruction-v1'
RUN_DIR = Path('/content/reconstruction-run')
RESTORE_ARCHIVE = False  # Enable to restore the archive downloaded at the bottom.
EPOCHS = 5
LIMITS = (512, 96, 96)
KEEP = 0.6
if DRIVE_RUN_NAME:
    from google.colab import drive
    drive.mount('/content/drive')
    RUN_DIR = Path('/content/drive/MyDrive') / DRIVE_RUN_NAME / 'reconstruction-run'
if RESTORE_ARCHIVE:
    from google.colab import files
    if RUN_DIR.exists():
        raise FileExistsError('Restore into a fresh Colab runtime to preserve the existing run.')
    uploaded = files.upload()
    archive_bytes = uploaded['reconstruction-checkpoint.zip']
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as saved:
        known = {'manifest.json', 'selection.json', 'metrics.json'} | {
            f'{method}.{suffix}' for method in ('full', 'structural', 'adaptive')
            for suffix in ('pt', 'json', 'png')
        }
        entries = [f'{RUN_DIR.name}/{name}' for name in known if f'{RUN_DIR.name}/{name}' in saved.namelist()]
        saved.extractall(RUN_DIR.parent, members=entries)
command('-m', 'mol_reconstruction.train', '--device', DEVICE, '--output', RUN_DIR,
        '--epochs', EPOCHS, '--limits', *LIMITS, '--keep', KEEP)
""")
    add("code", """
results = json.loads((RUN_DIR / 'metrics.json').read_text())
for method, report in results['methods'].items():
    print(method)
    print({name: None if report['test'][name] is None else round(report['test'][name], 4) for name in (
        'atom_element_accuracy', 'bond_accuracy', 'mean_positions', 'validity', 'exact_constitution')})
    display(Image(filename=str(RUN_DIR / f'{method}.png')))
""")
    add("code", """
archive_path = shutil.make_archive('/content/reconstruction-checkpoint', 'zip',
                                  root_dir=RUN_DIR.parent, base_dir=RUN_DIR.name)
print('Download this archive from the Files panel before disconnecting:', archive_path)
""")
    notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    (root / "Molecular_Graph_Reconstruction.ipynb").write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build(Path(__file__).resolve().parent.parent)
