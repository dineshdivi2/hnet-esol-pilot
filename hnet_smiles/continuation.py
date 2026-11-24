"""Replay ChEMBL 100K with matched data exposure and retained checkpoints."""

import hashlib
import json
import math
import time
from functools import partial

import torch
from torch.nn import functional as F

from mol_reconstruction.data import write_json
from .corpus import batches, packed
from .scale import BATCH_SIZE, RATIOS, SEED, WIDTH_SCALE
from .train import (DEVICE, checkpoint, create_model, evaluate, fix_boundary_selection,
                    forward, make_optimizer, parameter_count, ratio_penalty, routing_modules, smoke_check)

EPOCHS = 20
COMMON_EPOCH = 6
MANIFEST_SHA = "2fe0d30fbc7676b39683355c771c781fb58cef8eee603aaad51281fdcc584a7b"
SETTINGS = {"learned": (2, 2, ()), "fixed": (2, 2, (1983, 2875)), "uncompressed": (0, 5, ())}


def replay(name, manifest, directory, deadline, commit):
    content = manifest.read_bytes()
    if hashlib.sha256(content).hexdigest() != MANIFEST_SHA:
        raise ValueError("The original ChEMBL 100K manifest is required.")
    rows = {split: [entry["smiles"] for entry in entries]
            for split, entries in json.loads(content)["splits"].items()}
    depth, baseline_layers, strides = SETTINGS[name]
    ratios = RATIOS if depth else ()
    torch.manual_seed(SEED)
    model = create_model(depth, baseline_layers, width_scale=WIDTH_SCALE)
    model.init_weights()
    if strides:
        for (_, module), stride in zip(routing_modules(model), strides, strict=True):
            module.register_forward_hook(partial(fix_boundary_selection, stride), with_kwargs=True)
    optimizer = make_optimizer(model, depth, 3e-4)
    startup = smoke_check(model, ratios, rows["train"][:32] if depth else None)
    identity = dict(name=name, baseline_layers=baseline_layers, width_scale=WIDTH_SCALE,
                    strides=list(strides), seed=SEED, manifest_sha256=MANIFEST_SHA,
                    gpu=torch.cuda.get_device_name(), parameters=parameter_count(model))
    report = dict(identity=identity, startup=startup, history=[], best_epoch=None, common_epoch=COMMON_EPOCH)
    best_bpb = math.inf
    total_bytes = total_steps = 0
    total_seconds = 0.0
    n_batches = math.ceil(len(rows["train"]) / BATCH_SIZE)
    print(f"{name}: startup checks passed, training to {EPOCHS} passes", flush=True)
    for epoch in range(1, EPOCHS + 1):
        bpb_nats = torch.zeros((), device=DEVICE)
        objective_sum = torch.zeros((), device=DEVICE)
        norm_sum = torch.zeros((), device=DEVICE)
        pass_bytes = 0
        model.train()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for step, lines in enumerate(batches(rows["train"], BATCH_SIZE, SEED + epoch), start=1):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Training budget elapsed for {name}; completed checkpoints are in the Volume.")
            ids, targets, ends, longest = packed(lines, DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits, routes = forward(model, ids, ends, longest)
            losses = F.cross_entropy(logits.float(), targets, reduction="none")
            loss = losses.mean()
            if name == "learned":
                loss = loss + 0.03 * ratio_penalty(routes, ratios)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            bpb_nats += (losses.detach() * (targets < 256)).sum()
            objective_sum += loss.detach()
            norm_sum += grad_norm.detach()
            pass_bytes += ids.numel() - len(lines)
            total_steps += 1
            halfway = 7 <= epoch <= 12 and step == n_batches // 2
            if not halfway and step != n_batches:
                continue
            torch.cuda.synchronize()
            total_seconds += time.perf_counter() - start
            exposure = epoch - 0.5 if halfway else epoch
            validation = evaluate(model, rows["validation"], BATCH_SIZE, collect=False)
            row = dict(epoch=exposure, steps=total_steps, bytes=total_bytes + pass_bytes,
                       training_seconds=total_seconds, train_bpb=float(bpb_nats) / (pass_bytes * math.log(2)),
                       train_objective_mean=float(objective_sum) / step, grad_norm_mean=float(norm_sum) / step,
                       validation_bpb=validation["bits_per_byte"])
            report["history"].append(row)
            state = dict(identity=identity, epoch=exposure, model=model.state_dict(),
                         optimizer=optimizer.state_dict(), steps=total_steps, bytes=row["bytes"])
            checkpoint(directory / f"{name}-latest.pt", state)
            if exposure == COMMON_EPOCH:
                checkpoint(directory / f"{name}-a.pt", state)
            if row["validation_bpb"] < best_bpb:
                best_bpb = row["validation_bpb"]
                report.update(best_epoch=exposure, best_validation_bpb=best_bpb)
                checkpoint(directory / f"{name}-best.pt", state)
            write_json(directory / f"{name}-pretraining.json", report)
            commit()
            print(f"{name} pass {exposure}: train {row['train_bpb']:.4f}, validation {row['validation_bpb']:.4f} BPB",
                  flush=True)
            model.train()
            torch.cuda.synchronize()
            start = time.perf_counter()
        total_bytes += pass_bytes
    if depth:
        traces = {}
        for label in ("a", "best"):
            state = torch.load(directory / f"{name}-{label}.pt", weights_only=True, map_location="cpu")
            model.load_state_dict(state["model"])
            boundaries = []
            metrics = evaluate(model, rows["validation"], BATCH_SIZE, collect=True, boundary_rows=boundaries)
            traces[label] = dict(epoch=state["epoch"], stages=metrics["stages"], boundaries=boundaries)
        write_json(directory / f"{name}-boundary-traces.json", traces)
    commit()
    return {key: report[key] for key in ("identity", "best_epoch", "best_validation_bpb")}
