"""Train the three Phase 6 architectures from scratch on nested ChEMBL 1M."""

import gzip
import hashlib
import json
from collections import Counter
from functools import partial

import torch

from .architectures import parameter_budget
from .deep_comparison import BASE_RATE, fresh, run_to, save
from .continuation import MANIFEST_SHA
from .scale import RATIOS, calibrate_strides
from .train import fix_boundary_selection, routing_modules

FULL_SHA = "12a6b459f8f6890c7fa6678c1559bba2e85fcb89b3428ef3a50b672203448dd7"
PASSES = 5
RATES = {"learned": BASE_RATE, "fixed": BASE_RATE, "byte": 6e-4}


def verify_checkpoints(root, run_id, manifest_dir):
    load_splits(manifest_dir)
    records = {}
    for name, rate in RATES.items():
        directory = root / f"{run_id}-{name}"
        report = json.loads((directory / "metrics.json").read_bytes())
        identity = report["identity"]
        history = report["history"]
        expected = (name, rate, FULL_SHA, 512, parameter_budget("byte" if name == "byte" else "deep"))
        if tuple(identity[key] for key in ("model", "base_lr", "manifest_sha256", "batch_size", "parameters")) != expected:
            raise ValueError(f"Unexpected configuration for {name}")
        if report["status"] != "complete" or len(history) != PASSES:
            raise ValueError(f"Incomplete training for {name}")
        best = min(history, key=lambda row: row["validation_bpb"])
        if report["best_pass"] != best["pass_number"] or report["best_validation_bpb"] != best["validation_bpb"]:
            raise ValueError(f"Inconsistent best checkpoint for {name}")
        for epoch, row in enumerate(history, 1):
            if (row["pass_number"], row["bytes"], row["updates"]) != (epoch, 55_277_691 * epoch, 1954 * epoch):
                raise ValueError(f"Incorrect exposure for {name} pass {epoch}")
        files = {f"pass-{epoch:02d}.pt": epoch for epoch in range(1, PASSES + 1)}
        files.update({"best.pt": report["best_pass"], "latest.pt": PASSES})
        for filename, epoch in files.items():
            with torch.serialization.safe_globals([Counter]):
                state = torch.load(directory / filename, weights_only=True, map_location="cpu", mmap=True)
            if state["identity"] != identity or state["epoch"] != epoch or not state["model"]:
                raise ValueError(f"Invalid model metadata in {name}/{filename}")
            if filename == "latest.pt":
                optimizer = state["optimizer"]
                steps = {int(entry["step"]) for entry in optimizer["state"].values()}
                if steps != {PASSES * 1954} or not optimizer["param_groups"]:
                    raise ValueError(f"Invalid AdamW update state for {name}: {steps}")
        records[name] = dict(files=files, optimizer_update=PASSES * 1954, best_pass=report["best_pass"])
    return records


def load_splits(manifest_dir):
    full = (manifest_dir / "manifest-full.json.gz").read_bytes()
    subset = (manifest_dir / "manifest.json").read_bytes()
    if hashlib.sha256(full).hexdigest() != FULL_SHA or hashlib.sha256(subset).hexdigest() != MANIFEST_SHA:
        raise ValueError("Expected the verified nested ChEMBL manifests")
    large = json.loads(gzip.decompress(full))["splits"]
    small = json.loads(subset)["splits"]
    if len(large["train"]) != 1_000_000 or len(small["train"]) != 100_000:
        raise ValueError("Unexpected training split size")
    if large["train"][:100_000] != small["train"]:
        raise ValueError("The 100K split must be an exact training prefix")
    if any(large[split] != small[split] or len(large[split]) != 4096 for split in ("validation", "test")):
        raise ValueError("Held-out splits changed")
    return {split: [row["smiles"] for row in large[split]] for split in ("train", "validation")}


def fixed_strides(training):
    lengths = [len(text.encode()) + 1 for text in training]
    target = sum(lengths)
    targets = []
    for ratio in RATIOS:
        target = round(target / ratio)
        targets.append({"output_positions": target})
    strides = calibrate_strides(lengths, targets)
    achieved = []
    for stride in strides:
        lengths = [1 + (length - 1) * 1000 // stride for length in lengths]
        achieved.append(sum(lengths))
    return dict(strides=strides, target_positions=[value["output_positions"] for value in targets],
                fixed_positions=achieved, split="train")


def pretrain(name, manifest_dir, output, deadline, commit):
    rows = load_splits(manifest_dir)
    training, validation = rows["train"], rows["validation"]
    pass_bytes = sum(len(text.encode()) for text in training)
    if pass_bytes != 55_277_691:
        raise ValueError("The training byte count does not match the frozen metadata")
    model, optimizer, identity = fresh(name, RATES[name], pass_bytes // 2)
    identity.update(manifest_sha256=FULL_SHA, warmup_policy="half training pass by raw byte exposure",
                    training_molecules=len(training), validation_molecules=len(validation),
                    requested_passes=PASSES)
    report = dict(identity=identity, history=[])
    if name == "fixed":
        policy = fixed_strides(training)
        report["fixed_calibration"] = policy
        for (_, module), stride in zip(routing_modules(model), policy["strides"], strict=True):
            module.register_forward_hook(partial(fix_boundary_selection, stride), with_kwargs=True)
    try:
        run_to(model, optimizer, report, training, validation, output, PASSES, deadline, commit,
               archive_passes=True)
    except (TimeoutError, FloatingPointError) as error:
        report.update(status="deadline_reached" if isinstance(error, TimeoutError) else "unstable",
                      stop_reason=str(error))
        save(output, report, commit)
    return {key: report[key] for key in ("status", "best_pass", "best_validation_bpb") if key in report}
