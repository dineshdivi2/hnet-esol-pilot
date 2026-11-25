"""Run one bounded, pinned original H-Net smoke test on a Modal Ada GPU."""

import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import time

import modal


ROOT = Path(__file__).resolve().parents[1]
REMOTE = PurePosixPath("/opt/hnet-smiles")
UPSTREAM = PurePosixPath("/opt/original-hnet")
RUNS = PurePosixPath("/runs")
REVISION = "3673fe1217ebeb0d1438c7c71d58d32bdd190ec2"
FLASH_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.0.post2/"
    "flash_attn-2.8.0.post2+cu12torch2.6cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
    "#sha256=a2566ec0cc6cf2330252030f8bf41f87fea11503a211e1f76b552c038d38af77"
)
VOLUME_NAME = "original-hnet-smiles-smoke"
TWO_STAGE_TIMEOUT = 7200
CONTROL_TIMEOUT = 1800
CHEMBL_TIMEOUT = 6600
REPLAY_HNET_TIMEOUT = 5400
REPLAY_BYTE_TIMEOUT = 2700
TRANSFER_TIMEOUT = 1800
PROFILE_TIMEOUT = 900
CALIBRATION_TIMEOUT = 1500
DEEP_COMPARISON_TIMEOUT = 2100
DEEP_EXTENSION_TIMEOUT = 720
MILLION_TIMEOUT = 2700
MILLION_TRANSFER_TIMEOUT = 720
CONSISTENCY_TIMEOUT = 3600


def install_cuda_toolchain():
    """Install the binary dependencies and validate the wheel ABI on CPU."""
    pip = [sys.executable, "-m", "pip", "install", "--no-cache-dir"]
    steps = [
        [*pip, "torch==2.6.0", "--index-url", "https://download.pytorch.org/whl/cu126"],
        [*pip, "triton==3.2.0", "setuptools==75.8.2", "wheel", "packaging", "ninja",
         "rdkit==2026.9.2", "selfies==2.2.0", "transformers==4.53.2", "einops"],
        [sys.executable, "-c", "import torch; assert torch.version.cuda == '12.6'; "
         "assert torch.compiled_with_cxx11_abi()"],
        [*pip, "--no-deps", FLASH_WHEEL],
        [sys.executable, "-c", "import flash_attn; assert flash_attn.__version__ == '2.8.0.post2'"],
    ]
    for command in steps:
        subprocess.run(command, check=True)


def build_cuda_dependencies():
    """Build the pinned source extensions for the L4 before GPU allocation."""
    # The pinned setup scripts pass explicit -gencode arguments, overriding
    # TORCH_CUDA_ARCH_LIST. Restrict Ninja's NVCC invocation at build time.
    wrapper = Path("/tmp/hnet-nvcc-l4")
    wrapper.write_text(
        "#!/bin/bash\n"
        "args=()\n"
        'while (( $# )); do\n'
        '  case "$1" in\n'
        "    -gencode|--threads) shift 2 ;;\n"
        "    --ptxas-options=-v) shift ;;\n"
        '    *) args+=("$1"); shift ;;\n'
        "  esac\n"
        "done\n"
        'exec /usr/local/cuda/bin/nvcc "${args[@]}" -gencode arch=compute_89,code=sm_89\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    env = dict(os.environ, PYTORCH_NVCC=str(wrapper))
    steps = [
        ["git", "init", str(UPSTREAM)],
        ["git", "-C", str(UPSTREAM), "fetch", "--depth", "1",
         "https://github.com/goombalab/hnet.git", REVISION],
        ["git", "-C", str(UPSTREAM), "checkout", "--detach", "FETCH_HEAD"],
        [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-build-isolation",
         "-e", str(UPSTREAM)],
        # Verify binary linkage on CPU. Importing Mamba's Python package also
        # initializes Triton's CUDA driver, which needs the L4.
        [sys.executable, "-c", "import torch, causal_conv1d_cuda, selective_scan_cuda"],
    ]
    for command in steps:
        subprocess.run(command, check=True, env=env)


image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .run_function(install_cuda_toolchain, cpu=(2, 2), memory=(8192, 8192), timeout=600)
    .apt_install("clang")  # The image's Python uses clang++ to link native extensions.
    .env({"TORCH_CUDA_ARCH_LIST": "8.9", "MAX_JOBS": "2",
          "MAMBA_FORCE_BUILD": "TRUE", "CAUSAL_CONV1D_FORCE_BUILD": "TRUE"})
    .run_function(build_cuda_dependencies, cpu=(2, 2), memory=(8192, 8192), timeout=1200)
)
for file in (
    "hnet_smiles/__init__.py", "hnet_smiles/corpus.py", "hnet_smiles/train.py",
    "mol_reconstruction/__init__.py", "mol_reconstruction/data.py", "profile_entities.py",
):
    image = image.add_local_file(ROOT / file, str(REMOTE / file), copy=True)
image = image.env({"PYTHONPATH": str(REMOTE)}).run_commands(
    # Pip found these in Modal's builder-only SDK bundle during run_function.
    "python -m pip install --no-cache-dir typing-extensions==4.16.0 idna==3.20 certifi==2026.10.19",
    "timeout 120s python -u -m hnet_smiles.train --prepare-only --output /opt/prepared-smiles",
)

app = modal.App("original-hnet-smiles-smoke")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
chembl_image = image.add_local_file(ROOT / "hnet_smiles/scale.py", str(REMOTE / "hnet_smiles/scale.py"), copy=True)
replay_image = chembl_image.add_local_file(
    ROOT / "hnet_smiles/continuation.py", str(REMOTE / "hnet_smiles/continuation.py"), copy=True
)
transfer_image = replay_image.add_local_file(
    ROOT / "hnet_smiles/downstream.py", str(REMOTE / "hnet_smiles/downstream.py"), copy=True
)
profile_image = replay_image.add_local_file(
    ROOT / "hnet_smiles/profile_scale.py", str(REMOTE / "hnet_smiles/profile_scale.py"), copy=True
)
depth_image = profile_image.add_local_file(
    ROOT / "hnet_smiles/architectures.py", str(REMOTE / "hnet_smiles/architectures.py"), copy=True
)
hierarchy_image = transfer_image
for module in ("boundary_audit.py", "decoder_audit.py", "hierarchical_probe.py"):
    hierarchy_image = hierarchy_image.add_local_file(
        ROOT / "hnet_smiles" / module, str(REMOTE / "hnet_smiles" / module), copy=True
    )
calibration_image = depth_image
for module in ("downstream.py", "hierarchical_probe.py", "batch_calibration.py"):
    calibration_image = calibration_image.add_local_file(
        ROOT / "hnet_smiles" / module, str(REMOTE / "hnet_smiles" / module), copy=True
    )
comparison_image = calibration_image.add_local_file(
    ROOT / "hnet_smiles/deep_comparison.py", str(REMOTE / "hnet_smiles/deep_comparison.py"), copy=True
)
million_image = comparison_image.add_local_file(
    ROOT / "hnet_smiles/million_pretraining.py", str(REMOTE / "hnet_smiles/million_pretraining.py"), copy=True
)
million_transfer_image = million_image
for module in ("structure_retrieval.py", "million_transfer.py"):
    million_transfer_image = million_transfer_image.add_local_file(
        ROOT / "hnet_smiles" / module, str(REMOTE / "hnet_smiles" / module), copy=True
    )
consistency_image = million_transfer_image
for module in ("boundary_audit.py", "decoder_audit.py", "molecular_consistency.py", "consistency_data.py",
               "consistency_experiment.py"):
    consistency_image = consistency_image.add_local_file(
        ROOT / "hnet_smiles" / module, str(REMOTE / "hnet_smiles" / module), copy=True
    )


def valid_run_id(run_id):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", run_id):
        raise ValueError("Use a lowercase run ID of up to 48 letters, digits, and dashes.")
    return run_id


def run_smoke(directory, persist):
    directory.mkdir(exist_ok=False)
    (directory / "started.txt").write_text(REVISION + "\n", encoding="utf-8")
    persist()
    # Persist the marker before expensive work so a replay cannot restart this run.
    report = {"run_id": directory.name, "revision": REVISION, "epochs_completed": 0}
    try:
        shutil.copyfile("/opt/prepared-smiles/manifest.json", directory / "manifest.json")
        for epoch in (1, 2):
            command = [sys.executable, "-u", "-m", "hnet_smiles.train",
                       "--upstream", str(UPSTREAM), "--output", str(directory),
                       "--variants", "one_2", "--limit", "48", "--batch-size", "8",
                       "--epochs", str(epoch)]
            with (directory / f"epoch-{epoch}.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=360)
            measured = json.loads((directory / "one_2.json").read_text(encoding="utf-8"))
            if [row["epoch"] for row in measured["history"]] != list(range(1, epoch + 1)):
                raise RuntimeError("Expected training to advance one epoch per fresh process.")
            if measured["resumed_from_epoch"] != epoch - 1:
                raise RuntimeError("The training process did not start from the expected checkpoint.")
            gradient = measured["smoke"]["router_gradient_l1"]
            if not math.isfinite(gradient) or gradient <= 0 or not (directory / "one_2.pt").is_file():
                raise RuntimeError("Router gradient or checkpoint evidence is missing.")
            report.update(epochs_completed=epoch, training=measured)
            if epoch == 1:
                shutil.copyfile(directory / "one_2.pt", directory / "epoch-1.pt")
            (directory / f"epoch-{epoch}.json").write_text(json.dumps(measured, indent=2), encoding="utf-8")
            persist()
            print(f"Original H-Net epoch {epoch} completed", flush=True)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (directory / "smoke-status.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        persist()
    return report


@app.function(image=image, gpu=["L4", "L40S"], cpu=(1, 1), memory=(8192, 8192),
              timeout=900, startup_timeout=90, retries=0, max_containers=1,
              scaledown_window=2, volumes={str(RUNS): volume})
def smoke(run_id: str):
    return run_smoke(Path(RUNS) / valid_run_id(run_id), volume.commit)


def run_full_training(run_id, variants, timeout, diagnostics=()):
    from hnet_smiles.train import main as train

    deadline = time.monotonic() + timeout - 180
    directory = Path(RUNS) / valid_run_id(run_id)
    directory.mkdir(exist_ok=False)
    (directory / "started.txt").write_text(REVISION + "\n", encoding="utf-8")
    shutil.copyfile("/opt/prepared-smiles/manifest.json", directory / "manifest.json")
    volume.commit()
    train(["--upstream", str(UPSTREAM), "--output", str(directory),
           "--batch-size", "16", "--epochs", "5", *diagnostics,
           "--variants", *variants], on_progress=volume.commit, deadline=deadline)
    volume.commit()
    return {variant: json.loads((directory / f"{variant}.json").read_text(encoding="utf-8"))
            for variant in variants}


@app.function(image=image, gpu=["L4", "L40S"], cpu=(1, 1), memory=(8192, 8192),
              timeout=TWO_STAGE_TIMEOUT, startup_timeout=90, retries=0, max_containers=1,
              scaledown_window=2, volumes={str(RUNS): volume})
def two_stage(run_id: str):
    report = run_full_training(run_id, ("two_23",), TWO_STAGE_TIMEOUT, ("--epoch-diagnostics",))["two_23"]
    return {key: report[key] for key in ("identity", "smoke", "history", "best_epoch", "stop_reason")}


@app.function(image=image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=CONTROL_TIMEOUT, startup_timeout=90, retries=0, max_containers=1,
              scaledown_window=2, volumes={str(RUNS): volume})
def comparison_controls(run_id: str):
    reports = run_full_training(run_id, ("two_fixed", "byte_2"), CONTROL_TIMEOUT)
    return {variant: {key: report[key] for key in ("identity", "parameters", "smoke", "history", "best_epoch")}
            for variant, report in reports.items()}


@app.local_entrypoint()
def main(run_id: str, full_two_stage: bool = False, controls: bool = False,
         chembl: bool = False, replay: str = "", transfer: str = "", profile: bool = False,
         depth_profile: bool = False, hierarchy_audit: bool = False, calibrate_batches: bool = False,
         deep_comparison: bool = False, deep_extension: str = "", million: bool = False,
         million_transfer: str = "", molecular_consistency: bool = False, verify_million: str = "",
         resume_consistency: bool = False):
    if sum((full_two_stage, controls, chembl, bool(replay), bool(transfer), profile,
            depth_profile, hierarchy_audit, calibrate_batches, deep_comparison, bool(deep_extension), million,
            bool(million_transfer), molecular_consistency, bool(verify_million), resume_consistency)) > 1:
        raise ValueError("Select one training mode.")
    if verify_million:
        result = verify_million_files.remote(valid_run_id(verify_million), valid_run_id(run_id))
        print(json.dumps(result, indent=2))
        return
    if molecular_consistency or resume_consistency:
        print(json.dumps(compare_molecular_consistency.remote(valid_run_id(run_id), resume_consistency), indent=2))
        return
    if million_transfer:
        print(json.dumps(transfer_million.remote(valid_run_id(run_id), valid_run_id(million_transfer)), indent=2))
        return
    if million:
        inputs = [(valid_run_id(run_id), name) for name in ("learned", "fixed", "byte")]
        for (_, name), result in zip(inputs, pretrain_million.starmap(inputs, return_exceptions=True), strict=True):
            print(json.dumps({name: result if isinstance(result, dict) else str(result)}, indent=2))
        return
    if deep_extension:
        names = deep_extension.split(",")
        if set(names) - {"learned", "fixed", "byte"} or len(names) != len(set(names)):
            raise ValueError("Select unique comparison arms separated by commas.")
        inputs = [(valid_run_id(run_id), name) for name in names]
        for (_, name), result in zip(inputs, extend_deep.starmap(inputs, return_exceptions=True), strict=True):
            print(json.dumps({name: result if isinstance(result, dict) else str(result)}, indent=2))
        return
    if deep_comparison:
        inputs = [(valid_run_id(run_id), name) for name in ("learned", "fixed", "byte")]
        for (_, name), result in zip(inputs, compare_deep.starmap(inputs, return_exceptions=True), strict=True):
            print(json.dumps({name: result if isinstance(result, dict) else str(result)}, indent=2))
        return
    if calibrate_batches:
        inputs = [(valid_run_id(run_id), name) for name in ("a", "b", "c", "d")]
        for (_, name), result in zip(inputs, calibrate_deep.starmap(inputs, return_exceptions=True), strict=True):
            print(json.dumps({name: result if isinstance(result, dict) else str(result)}, indent=2))
        return
    if hierarchy_audit:
        print(json.dumps(audit_hierarchy.remote(valid_run_id(run_id)), indent=2))
        return
    if depth_profile:
        print(json.dumps(profile_deep_chembl.remote(valid_run_id(run_id)), indent=2))
        return
    if profile:
        print(json.dumps(profile_chembl.remote(valid_run_id(run_id)), indent=2))
        return
    if transfer:
        if transfer not in ("common", "best"):
            raise ValueError("Select common or best transfer checkpoints.")
        print(json.dumps(transfer_checkpoints.remote(valid_run_id(run_id), transfer), indent=2))
        return
    if replay:
        if replay == "uncompressed":
            result = replay_byte.remote(valid_run_id(run_id))
        elif replay in ("learned", "fixed"):
            result = replay_hnet.remote(valid_run_id(run_id), replay)
        else:
            raise ValueError("Replay learned, fixed or uncompressed.")
        print(json.dumps(result, indent=2))
        return
    if chembl:
        task = chembl_comparison
    elif controls:
        task = comparison_controls
    else:
        task = two_stage if full_two_stage else smoke
    print(json.dumps(task.remote(valid_run_id(run_id)), indent=2))


@app.function(image=chembl_image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=CHEMBL_TIMEOUT, startup_timeout=90, retries=0, max_containers=1,
              scaledown_window=2, volumes={str(RUNS): volume})
def chembl_comparison(run_id: str):
    from hnet_smiles.scale import compare

    deadline = time.monotonic() + CHEMBL_TIMEOUT - 180
    root = Path(RUNS)
    manifest = root / "chembl36-nested-v1" / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError("Prepare the 100K ChEMBL subset on CPU first.")
    directory = root / valid_run_id(run_id)
    directory.mkdir(exist_ok=False)
    volume.commit()
    return compare(manifest, directory, deadline, volume.commit)


def replay_one(run_id, name, timeout):
    from hnet_smiles.continuation import replay

    deadline = time.monotonic() + timeout - 120
    root = Path(RUNS)
    directory = root / valid_run_id(run_id)
    directory.mkdir(exist_ok=True)
    with (directory / f"{name}-started.txt").open("x", encoding="utf-8") as marker:
        marker.write(REVISION + "\n")
    volume.commit()
    return replay(name, root / "chembl36-nested-v1" / "manifest.json", directory, deadline, volume.commit)


@app.function(image=replay_image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=REPLAY_HNET_TIMEOUT, startup_timeout=90, retries=0, max_containers=1,
              scaledown_window=2, volumes={str(RUNS): volume})
def replay_hnet(run_id: str, name: str):
    return replay_one(run_id, name, REPLAY_HNET_TIMEOUT)


@app.function(image=replay_image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=REPLAY_BYTE_TIMEOUT, startup_timeout=90, retries=0, max_containers=1,
              scaledown_window=2, volumes={str(RUNS): volume})
def replay_byte(run_id: str):
    return replay_one(run_id, "uncompressed", REPLAY_BYTE_TIMEOUT)


@app.function(image=transfer_image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=TRANSFER_TIMEOUT, startup_timeout=90, retries=0, max_containers=1,
              scaledown_window=2, volumes={str(RUNS): volume})
def transfer_checkpoints(run_id: str, selection: str):
    from hnet_smiles.downstream import evaluate

    root = Path(RUNS)
    directory = root / valid_run_id(run_id)
    manifest = root / "chembl36-transfer-v1.json"
    label = {"common": "a", "best": "best"}[selection]
    checkpoints = [f"{name}-{label}" for name in ("learned", "fixed", "uncompressed")]
    if not manifest.is_file() or not all((directory / f"{name}.pt").is_file() for name in checkpoints):
        raise FileNotFoundError("The transfer manifest and the three selected checkpoints are required.")
    with (directory / f"downstream-{selection}-started.txt").open("x", encoding="utf-8") as marker:
        marker.write(REVISION + "\n")
    volume.commit()
    output = directory / "downstream.json"
    evaluate(manifest, directory, output, commit=volume.commit, deadline=time.monotonic() + TRANSFER_TIMEOUT - 90,
             checkpoint_selection=checkpoints)
    volume.commit()
    return {"output": str(output)}


@app.function(image=profile_image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=PROFILE_TIMEOUT, startup_timeout=90, retries=0, max_containers=1,
              scaledown_window=2, volumes={str(RUNS): volume})
def profile_chembl(run_id: str):
    from hnet_smiles.profile_scale import profile

    deadline = time.monotonic() + PROFILE_TIMEOUT - 30
    root = Path(RUNS)
    directory = root / valid_run_id(run_id)
    directory.mkdir(exist_ok=False)
    volume.commit()
    profile(root / "chembl36-nested-v1" / "manifest.json", directory, deadline, volume.commit)
    volume.commit()
    return {"output": str(directory / "profiling.json")}


@app.function(image=depth_image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=PROFILE_TIMEOUT, startup_timeout=90, retries=0, max_containers=1,
              scaledown_window=2, volumes={str(RUNS): volume})
def profile_deep_chembl(run_id: str):
    from hnet_smiles.architectures import profile_depths

    deadline = time.monotonic() + PROFILE_TIMEOUT - 30
    root = Path(RUNS)
    directory = root / valid_run_id(run_id)
    directory.mkdir(exist_ok=False)
    volume.commit()
    return profile_depths(root / "chembl36-nested-v1" / "manifest.json", directory, deadline, volume.commit)


@app.function(image=hierarchy_image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=PROFILE_TIMEOUT, startup_timeout=90, retries=0, max_containers=1,
              scaledown_window=2, volumes={str(RUNS): volume})
def audit_hierarchy(run_id: str):
    from hnet_smiles.decoder_audit import audit
    from hnet_smiles.hierarchical_probe import evaluate

    deadline = time.monotonic() + PROFILE_TIMEOUT - 30
    root = Path(RUNS)
    directory = root / valid_run_id(run_id)
    directory.mkdir(exist_ok=False)
    checkpoint_path = root / "chembl36-ceiling-01" / "learned-best.pt"
    audit(root / "chembl36-nested-v1" / "manifest.json", checkpoint_path,
          directory / "decoder-audit.json", deadline=deadline, commit=volume.commit)
    evaluate(root / "chembl36-transfer-v1.json", checkpoint_path,
             directory / "hierarchical-probe.json", deadline=deadline, commit=volume.commit)
    volume.commit()
    return {"output": str(directory)}


@app.function(image=calibration_image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=CALIBRATION_TIMEOUT, startup_timeout=90, retries=0, max_containers=4,
              scaledown_window=2, volumes={str(RUNS): volume})
def calibrate_deep(run_id: str, name: str):
    from hnet_smiles.batch_calibration import SETTINGS, calibrate

    if name not in SETTINGS:
        raise ValueError("Unknown calibration configuration")
    deadline = time.monotonic() + CALIBRATION_TIMEOUT - 90
    root = Path(RUNS)
    # Use independent top-level paths so concurrent Volume writers share no files.
    directory = root / f"{valid_run_id(run_id)}-{name}"
    directory.mkdir(exist_ok=False)
    volume.commit()
    return calibrate(name, root / "chembl36-nested-v1" / "manifest.json", directory, deadline, volume.commit)


@app.function(image=comparison_image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=DEEP_COMPARISON_TIMEOUT, startup_timeout=90, retries=0, max_containers=3,
              scaledown_window=2, volumes={str(RUNS): volume})
def compare_deep(run_id: str, name: str):
    from hnet_smiles.deep_comparison import compare

    deadline = time.monotonic() + DEEP_COMPARISON_TIMEOUT - 90
    root = Path(RUNS)
    calibration = root / "chembl36-batch-calibration-01-a"
    directory = root / f"{valid_run_id(run_id)}-{name}"
    directory.mkdir(exist_ok=False)
    volume.commit()
    return compare(name, root / "chembl36-nested-v1" / "manifest.json", calibration, directory,
                   deadline, volume.commit)


@app.function(image=comparison_image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=DEEP_EXTENSION_TIMEOUT, startup_timeout=90, retries=0, max_containers=3,
              scaledown_window=2, volumes={str(RUNS): volume})
def extend_deep(run_id: str, name: str):
    from hnet_smiles.deep_comparison import extend

    deadline = time.monotonic() + DEEP_EXTENSION_TIMEOUT - 60
    root = Path(RUNS)
    previous = root / f"chembl36-deep-comparison-01-{name}"
    directory = root / f"{valid_run_id(run_id)}-{name}"
    directory.mkdir(exist_ok=False)
    return extend(name, root / "chembl36-nested-v1" / "manifest.json", previous, directory,
                  deadline, volume.commit)


@app.function(image=million_image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=MILLION_TIMEOUT, startup_timeout=90, retries=0, max_containers=3,
              scaledown_window=2, volumes={str(RUNS): volume})
def pretrain_million(run_id: str, name: str):
    from hnet_smiles.million_pretraining import pretrain

    deadline = time.monotonic() + MILLION_TIMEOUT - 90
    root = Path(RUNS)
    output = root / f"{valid_run_id(run_id)}-{name}"
    output.mkdir(exist_ok=False)
    return pretrain(name, root / "chembl36-nested-v1", output, deadline, volume.commit)


@app.function(image=million_image, cpu=(1, 1), memory=(4096, 4096), timeout=300, retries=0,
              scaledown_window=2, volumes={str(RUNS): volume})
def verify_million_files(source_id: str, run_id: str):
    from hnet_smiles.million_pretraining import verify_checkpoints
    from mol_reconstruction.data import write_json

    root = Path(RUNS)
    result = verify_checkpoints(root, valid_run_id(source_id), root / "chembl36-nested-v1")
    write_json(root / f"{valid_run_id(run_id)}.json", result)
    volume.commit()
    return {name: {"checkpoints": len(row["files"]), "optimizer_update": row["optimizer_update"]}
            for name, row in result.items()}


@app.function(image=million_transfer_image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=MILLION_TRANSFER_TIMEOUT, startup_timeout=90, retries=0, max_containers=1,
              scaledown_window=2, volumes={str(RUNS): volume})
def transfer_million(run_id: str, source_id: str):
    from hnet_smiles.million_transfer import evaluate

    deadline = time.monotonic() + MILLION_TRANSFER_TIMEOUT - 60
    root = Path(RUNS)
    output = root / valid_run_id(run_id)
    output.mkdir(exist_ok=False)
    return evaluate(root, valid_run_id(source_id), root / "chembl36-nested-v1" / "manifest-full.json.gz",
                    root / "chembl36-million-transfer-v1.json", output / "transfer.json", deadline, volume.commit)


@app.function(image=consistency_image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192),
              timeout=CONSISTENCY_TIMEOUT, startup_timeout=90, retries=0, max_containers=1,
              scaledown_window=2, volumes={str(RUNS): volume})
def compare_molecular_consistency(run_id: str, resume: bool):
    from hnet_smiles.consistency_experiment import compare

    deadline = time.monotonic() + CONSISTENCY_TIMEOUT - 60
    root = Path(RUNS)
    directory = root / valid_run_id(run_id)
    if resume:
        if not (directory / "metrics.json").is_file():
            raise FileNotFoundError("No persisted continuation to resume")
    else:
        directory.mkdir(exist_ok=False)
    return compare(root, run_id, root / "chembl36-nested-v1", directory, deadline, volume.commit)
