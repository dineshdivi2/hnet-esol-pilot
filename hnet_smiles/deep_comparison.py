"""Compare deep routing controls using the original next-byte objective."""

import hashlib
import json
import math
import random
import time
from collections import Counter
from functools import partial

import torch

from mol_reconstruction.data import write_json
from .architectures import build_model, parameter_budget
from .batch_calibration import training_pass, VALIDATION_BATCH
from .continuation import MANIFEST_SHA
from .scale import RATIOS, SEED, calibrate_strides
from .train import (DEVICE, checkpoint, evaluate, fix_boundary_selection, make_optimizer,
                    parameter_count, routing_modules)

BATCH = 512
BASE_RATE = 3e-4
BYTE_RATES = (3e-4, 6e-4)
START_PASS = 5
END_PASS = 20
EXTENSION_PASSES = 3


def needs_extension(report):
    history = report["history"]
    if report["status"] != "complete" or len(history) != END_PASS or report["best_pass"] != END_PASS:
        return False
    scores = [row["validation_bpb"] for row in history[-3:]]
    return scores[0] > scores[1] > scores[2] and scores[0] - scores[2] >= .002


def fresh(name, rate, warmup):
    architecture = "byte" if name == "byte" else "deep"
    torch.manual_seed(SEED)
    model = build_model(architecture, DEVICE)
    model.init_weights()
    if parameter_count(model) != parameter_budget(architecture):
        raise RuntimeError("Unexpected parameter count")
    optimizer = make_optimizer(model, 0 if name == "byte" else 2, rate)
    identity = dict(model=name, seed=SEED, manifest_sha256=MANIFEST_SHA, batch_size=BATCH,
                    base_lr=rate, group_rates=[group["lr"] for group in optimizer.param_groups],
                    warmup_bytes=warmup, parameters=parameter_count(model), gpu=torch.cuda.get_device_name())
    return model, optimizer, identity


def imported_history(state, metrics, identity, pass_bytes):
    source = state["identity"]
    shared = ("base_lr", "batch_size", "manifest_sha256", "seed", "parameters", "group_rates", "warmup_bytes")
    if state["epoch"] != START_PASS or metrics["status"] != "complete" or metrics["identity"] != source:
        raise ValueError("Expected completed Phase 5 configuration A")
    if source["configuration"] != "a" or any(source[key] != identity[key] for key in shared):
        raise ValueError("Phase 5 checkpoint does not match Phase 6 conditions")
    history = metrics["history"]
    checkpoint_history = json.loads(json.dumps(state["report"]["history"]))
    if len(history) != START_PASS or history != checkpoint_history:
        raise ValueError("Checkpoint and published training history disagree")
    for index, row in enumerate(history, 1):
        if (row["pass_number"], row["bytes"], row["updates"]) != (index, pass_bytes * index, 196 * index):
            raise ValueError("Phase 5 training history is incomplete")
    return history


def fixed_calibration(training, learned_state):
    sample = random.Random(SEED).sample(training, 2048)
    teacher = build_model("deep", DEVICE)
    teacher.load_state_dict(learned_state["model"])
    stages = evaluate(teacher, sample, VALIDATION_BATCH, collect=True)["stages"]
    lengths = [len(text.encode()) + 1 for text in sample]
    strides = calibrate_strides(lengths, stages)
    achieved = []
    for stride in strides:
        lengths = [1 + (length - 1) * 1000 // stride for length in lengths]
        achieved.append(sum(lengths))
    return dict(strides=strides, training_molecules=len(sample), learned_positions=[s["output_positions"] for s in stages],
                fixed_positions=achieved, split="train", learned_checkpoint_pass=START_PASS)


def save(directory, report, commit):
    write_json(directory / "metrics.json", report)
    commit()


def load_checkpoint(path):
    with torch.serialization.safe_globals([Counter]):
        return torch.load(path, weights_only=True, map_location="cpu")


def run_to(model, optimizer, report, training, validation, directory, limit, deadline, commit, *,
           archive_passes=False):
    identity = report["identity"]
    history = report["history"]
    previous = history[-1] if history else {}
    best = report.get("best_validation_bpb", math.inf)
    ratios = RATIOS if identity["model"] == "learned" else ()
    report["status"] = "running"
    save(directory, report, commit)
    for epoch in range(len(history) + 1, limit + 1):
        row = training_pass(model, optimizer, training, identity, epoch, previous.get("bytes", 0),
                            identity["warmup_bytes"], deadline, ratios=ratios)
        validation_result = evaluate(model, validation, VALIDATION_BATCH, collect=True)
        bpb = validation_result["bits_per_byte"]
        if not math.isfinite(bpb):
            raise FloatingPointError(f"Nonfinite validation BPB at pass {epoch}")
        row.update(pass_number=epoch, bytes=previous.get("bytes", 0) + row["pass_bytes"],
                   updates=previous.get("updates", 0) + row["pass_updates"],
                   training_seconds=previous.get("training_seconds", 0.0) + row["pass_training_seconds"],
                   validation_bpb=bpb, routing=validation_result["stages"],
                   chunk_examples=validation_result["examples"])
        history.append(row)
        weights = dict(identity=identity, epoch=epoch, model=model.state_dict())
        if archive_passes:
            checkpoint(directory / f"pass-{epoch:02d}.pt", weights)
        if bpb < best:
            best = bpb
            report.update(best_pass=epoch, best_validation_bpb=bpb)
            checkpoint(directory / "best.pt", weights)
        checkpoint(directory / "latest.pt", weights | dict(optimizer=optimizer.state_dict(), report=report))
        save(directory, report, commit)
        print(f"{identity['model']} lr={identity['base_lr']}: pass {epoch}/{limit}, "
              f"{bpb:.4f} BPB, {row['training_seconds']:.1f} cumulative train seconds", flush=True)
        previous = row
    report["status"] = "complete"
    save(directory, report, commit)


def compare(name, manifest, calibration, directory, deadline, commit):
    content = manifest.read_bytes()
    if hashlib.sha256(content).hexdigest() != MANIFEST_SHA:
        raise ValueError("The frozen ChEMBL 100K manifest is required")
    splits = json.loads(content)["splits"]
    training, validation = ([row["smiles"] for row in splits[split]] for split in ("train", "validation"))
    pass_bytes = sum(len(text.encode()) for text in training)
    warmup = pass_bytes // 2
    report = dict(history=[])
    active_directory = directory
    try:
        if name == "byte":
            candidates = []
            for rate in BYTE_RATES:
                active_directory = directory / f"lr-{rate:g}"
                active_directory.mkdir()
                model, optimizer, identity = fresh(name, rate, warmup)
                report = dict(identity=identity, history=[])
                run_to(model, optimizer, report, training, validation, active_directory, START_PASS, deadline, commit)
                candidates.append((report["best_validation_bpb"], rate, active_directory))
                del model, optimizer
                torch.cuda.empty_cache()
            _, rate, selected = min(candidates)
            model, optimizer, identity = fresh(name, rate, warmup)
            state = load_checkpoint(selected / "latest.pt")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            report = state["report"]
            report["calibration"] = [{"base_lr": lr, "best_validation_bpb": score, "directory": location.name}
                                     for score, lr, location in candidates]
            checkpoint(directory / "best.pt", torch.load(selected / "best.pt", weights_only=True, map_location="cpu"))
            del state
        else:
            state = load_checkpoint(calibration / "latest.pt")
            model, optimizer, identity = fresh(name, BASE_RATE, warmup)
            metrics = json.loads((calibration / "metrics.json").read_bytes())
            history = imported_history(state, metrics, identity, pass_bytes)
            report = dict(identity=identity, history=[])
            if name == "learned":
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                report.update(history=history, resumed_from_pass=START_PASS,
                              best_pass=metrics["best_pass"], best_validation_bpb=metrics["best_validation_bpb"])
                checkpoint(directory / "best.pt", torch.load(calibration / "best.pt", weights_only=True,
                                                               map_location="cpu"))
            elif name == "fixed":
                report["fixed_calibration"] = fixed_calibration(training, state)
                for (_, module), stride in zip(routing_modules(model), report["fixed_calibration"]["strides"],
                                               strict=True):
                    module.register_forward_hook(partial(fix_boundary_selection, stride), with_kwargs=True)
            else:
                raise ValueError("Unknown comparison arm")
            del state
        active_directory = directory
        run_to(model, optimizer, report, training, validation, directory, END_PASS, deadline, commit)
    except (TimeoutError, FloatingPointError) as error:
        report.update(status="deadline_reached" if isinstance(error, TimeoutError) else "unstable",
                      stop_reason=str(error))
        save(active_directory, report, commit)
    return {key: report[key] for key in ("status", "best_pass", "best_validation_bpb") if key in report}


def extend(name, manifest, previous, directory, deadline, commit):
    content = manifest.read_bytes()
    if hashlib.sha256(content).hexdigest() != MANIFEST_SHA:
        raise ValueError("The frozen ChEMBL 100K manifest is required")
    report = json.loads((previous / "metrics.json").read_bytes())
    if not needs_extension(report):
        return {"status": "extension_not_indicated"}
    state = load_checkpoint(previous / "latest.pt")
    identity = report["identity"]
    if (state["epoch"], state["identity"]) != (END_PASS, identity):
        raise ValueError("Expected the matching pass-20 optimizer checkpoint")
    if json.loads(json.dumps(state["report"]["history"])) != report["history"]:
        raise ValueError("Pass-20 checkpoint and metrics disagree")
    splits = json.loads(content)["splits"]
    training, validation = ([row["smiles"] for row in splits[split]] for split in ("train", "validation"))
    model, optimizer, _ = fresh(name, identity["base_lr"], identity["warmup_bytes"])
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    del state
    if name == "fixed":
        for (_, module), stride in zip(routing_modules(model), report["fixed_calibration"]["strides"], strict=True):
            module.register_forward_hook(partial(fix_boundary_selection, stride), with_kwargs=True)
    checkpoint(directory / "best.pt", torch.load(previous / "best.pt", weights_only=True, map_location="cpu"))
    report["extension_from_pass"] = END_PASS
    try:
        run_to(model, optimizer, report, training, validation, directory, END_PASS + EXTENSION_PASSES,
               deadline, commit)
    except (TimeoutError, FloatingPointError) as error:
        report.update(status="deadline_reached" if isinstance(error, TimeoutError) else "unstable",
                      stop_reason=str(error))
        save(directory, report, commit)
    return {key: report[key] for key in ("status", "best_pass", "best_validation_bpb") if key in report}
