"""Create the self-contained notebook for the pinned original H-Net experiment."""

import base64
import io
import json
import textwrap
import zipfile
from pathlib import Path


def build(root):
    names = ("hnet_smiles/__init__.py", "hnet_smiles/corpus.py", "hnet_smiles/train.py",
             "mol_reconstruction/__init__.py", "mol_reconstruction/data.py", "profile_entities.py")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in names:
            archive.writestr(zipfile.ZipInfo(name, (2000, 1, 1, 0, 0, 0)),
                             (root / name).read_bytes().replace(b"\r\n", b"\n"), zipfile.ZIP_DEFLATED)
    encoded = "\n".join(f'    "{line}"' for line in textwrap.wrap(base64.b64encode(buffer.getvalue()).decode(), 100))
    cells = []

    def cell(kind, source):
        item = {"cell_type": kind, "id": f"original-hnet-{len(cells)}", "metadata": {},
                "source": source.strip().splitlines(keepends=True)}
        if kind == "code":
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell("markdown", """
# Original H-Net on SMILES bytes

Runs the released 2025 H-Net on three public MoleculeNet datasets. It starts with a single-stage smoke run, then compares three one-stage ratios and two stage orders against parameter-nearest upstream byte controls. The CUDA cells require Ampere or newer. Use an available free L4 or A100, and stop at preprocessing if the runtime offers only a T4. The notebook does not change kernels or request paid capacity.
""")
    cell("code", "%pip -q install rdkit==2026.9.2 selfies==2.2.0")
    cell("code", """
import base64, io, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path

SRC = Path('/content/original-hnet-smiles-src')
UPSTREAM = Path('/content/goombalab-hnet-3673fe1')
REVISION = '3673fe1217ebeb0d1438c7c71d58d32bdd190ec2'
RUNS = Path('/content/hnet-smiles-run')
DRIVE_FOLDER = None  # Set a folder name to persist checkpoints in your Drive.
ARCHIVE = (
""" + encoded + """
)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(ARCHIVE))) as source:
    source.extractall(SRC)
os.chdir(SRC)

def command(*args):
    subprocess.run(list(map(str, args)), check=True)

if DRIVE_FOLDER:
    from google.colab import drive
    drive.mount('/content/drive')
    RUNS = Path('/content/drive/MyDrive') / DRIVE_FOLDER / 'hnet-smiles-run'

def experiment(*args):
    command(sys.executable, '-m', 'hnet_smiles.train', '--upstream', UPSTREAM, *args)

experiment('--prepare-only', '--output', RUNS / 'sweep')
""")
    cell("code", """
import torch

if not torch.cuda.is_available():
    raise RuntimeError('No GPU assigned. The corpus manifest above is available.')
print('GPU:', torch.cuda.get_device_name(), 'compute capability:', torch.cuda.get_device_capability())
if torch.cuda.get_device_capability()[0] < 8:
    raise RuntimeError('The faithful CUDA path needs Ampere or newer. This GPU cannot run the pinned stack.')
if not UPSTREAM.exists():
    command('git', 'init', UPSTREAM)
revision = subprocess.run(['git', '-C', str(UPSTREAM), 'rev-parse', '--verify', 'HEAD'], capture_output=True, text=True)
if revision.returncode:
    command('git', '-C', UPSTREAM, 'fetch', '--depth', '1', 'https://github.com/goombalab/hnet.git', REVISION)
    command('git', '-C', UPSTREAM, 'checkout', '--detach', 'FETCH_HEAD')
elif revision.stdout.strip() != REVISION:
    raise RuntimeError('The existing upstream checkout has a different revision.')
command(sys.executable, '-m', 'pip', 'install', 'ninja', 'packaging', 'wheel', 'setuptools')
command(sys.executable, '-m', 'pip', 'install', '--no-build-isolation', '-e', UPSTREAM)
""")
    cell("code", """
# Smoke and resume on the same checkpoint, then run the preregistered ratio comparisons.
smoke_epochs = (2,) if (RUNS / 'smoke' / 'one_2.pt').exists() else (1, 2)
for stop_at in smoke_epochs:
    experiment('--output', RUNS / 'smoke', '--variants', 'one_2', '--limit', 48,
               '--batch-size', 8, '--epochs', stop_at)
experiment('--output', RUNS / 'sweep', '--epochs', 5, '--batch-size', 16)
""")
    cell("code", """
for path in sorted((RUNS / 'sweep').glob('*.json')):
    if path.name == 'manifest.json':
        continue
    run = json.loads(path.read_text())
    validation = run['validation']
    print(path.stem, 'params', run['parameters'], 'BPB', round(validation['bits_per_byte'], 3),
          'GPU seconds', round(sum(e['seconds'] for e in run['history']), 1),
          'peak MiB', round(max(e['peak_gpu_bytes'] for e in run['history']) / 2**20),
          'realized stage compression', [round(s['effective_compression'], 2) for s in validation['stages']])
    for example in validation['examples'][:3]:
        if example['stages']:
            print(' ', ' -> '.join(s['chunks'] for s in example['stages']))
archive_path = shutil.make_archive('/content/original-hnet-results', 'zip', root_dir=RUNS.parent, base_dir=RUNS.name)
print('Download the checkpoint and results archive from the Files panel:', archive_path)
""")
    notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5}
    (root / "Original_HNet_SMILES.ipynb").write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build(Path(__file__).resolve().parent.parent)
