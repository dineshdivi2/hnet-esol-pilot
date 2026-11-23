"""Generate the self-contained TPU experiment notebook."""

import base64
import io
import json
from pathlib import Path
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "hnet_smiles/__init__.py", "hnet_smiles/corpus.py",
    "hnet_smiles/tpu_model.py", "hnet_smiles/tpu_train.py",
    "hnet_smiles/boundary_audit.py", "hnet_smiles/bond_audit.py",
    "mol_reconstruction/__init__.py", "mol_reconstruction/data.py", "profile_entities.py",
)


def notebook():
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in SOURCES:
            archive.writestr(zipfile.ZipInfo(name), (ROOT / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    encoded = repr(base64.b64encode(bundle.getvalue()).decode())

    def cell(name, kind, code):
        data = dict(id=name, cell_type=kind, metadata={"id": name}, source=code.splitlines(keepends=True))
        if kind == "code":
            data.update(execution_count=None, outputs=[])
        return data

    return dict(nbformat=4, nbformat_minor=5, metadata={
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    }, cells=[
        cell("tpu-intro", "markdown", """# Learned SMILES chunking on TPU

This JAX experiment compares causal byte prediction with and without hierarchical
chunking. It is distinct from the released CUDA H-Net replication. Select a v5e-1
TPU runtime, then run the cells in order. Keep the default output path for
in-session resumption, or point it at an already mounted Drive folder for durable
epoch checkpoints. Test scoring is opt-in in the CLI.
"""),
        cell("tpu-setup", "code", textwrap.dedent(f"""
            import base64, io, os, subprocess, sys, zipfile
            from pathlib import Path
            subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'rdkit==2026.9.2',
                            'selfies==2.2.0', 'optax==0.2.5'], check=True)
            SRC = Path('/content/hnet-smiles-tpu-src')
            RUNS = Path('/content/hnet-smiles-tpu-run')
            SRC.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded}))) as archive:
                archive.extractall(SRC)
            def experiment(*args):
                subprocess.run([sys.executable, '-u', '-m', 'hnet_smiles.tpu_train',
                                '--require-tpu', *map(str, args)], cwd=SRC, check=True,
                               env=dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD='0'))
        """).lstrip()),
        cell("tpu-smoke", "code", textwrap.dedent("""
            experiment('--output', RUNS / 'smoke', '--check', '--limit', 48, '--width', 32,
                       '--batch-size', 8, '--epochs', 1, '--variants', 'byte', 'one_2', 'two_23')
            experiment('--output', RUNS / 'smoke', '--limit', 48, '--width', 32,
                       '--batch-size', 8, '--epochs', 2, '--variants', 'two_23')
        """).lstrip()),
        cell("tpu-sweep", "code", textwrap.dedent("""
            experiment('--output', RUNS / 'sweep', '--epochs', 3)
        """).lstrip()),
        cell("tpu-report", "code", textwrap.dedent("""
            import json, shutil
            sweep = RUNS / 'sweep'
            for path in sorted(sweep.glob('*.json')):
                if path.name == 'manifest.json':
                    continue
                report = json.loads(path.read_text())
                valid = report['validation']
                sizes = [round(stage['raw_bytes_per_chunk'], 2) for stage in valid['stages']]
                print(f"{path.stem:9} BPB={valid['bits_per_byte']:.4f} stage bytes/chunk={sizes}")
                for example in valid['examples'][:2]:
                    raw = example['smiles'].encode()
                    print(' ', example['smiles'])
                    for starts in example['starts_including_bos']:
                        edges = [max(start - 1, 0) for start in starts] + [len(raw)]
                        print('    ', ' | '.join(raw[a:b].decode() or '<BOS>' for a, b in zip(edges, edges[1:])))
            archive = shutil.make_archive('/content/hnet-smiles-tpu-results', 'zip', RUNS)
            print('Download from Files:', archive)
        """).lstrip()),
    ])


if __name__ == "__main__":
    (ROOT / "HNet_SMILES_TPU.ipynb").write_text(json.dumps(notebook(), indent=1) + "\n", encoding="utf-8")
