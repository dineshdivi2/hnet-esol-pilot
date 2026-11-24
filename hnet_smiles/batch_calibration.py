"""Calibrate deep learned H-Net at equal exposure on the frozen ChEMBL split."""

import hashlib
import json
import math
import random
import time

import torch
from torch.nn import functional as F

from mol_reconstruction.data import write_json
from .architectures import build_model, parameter_budget
from .continuation import MANIFEST_SHA
from .corpus import batches, packed
from .downstream import alternate_pairs, serialization_metrics
from .hierarchical_probe import READOUTS, project, readouts
from .scale import RATIOS, SEED
from .train import DEVICE, checkpoint, evaluate, forward, make_optimizer, parameter_count, ratio_penalty


SETTINGS = {"a": (512, 3e-4), "b": (512, 6e-4), "c": (1024, 3e-4), "d": (1024, 6e-4)}
PASSES = 5
VALIDATION_BATCH = 128


def learning_rate_factor(bytes_after_batch, warmup_bytes):
    return min(bytes_after_batch / warmup_bytes, 1.0)


def choose_configuration(reports):
    if set(reports) != set(SETTINGS) or any(row["status"] not in ("complete", "unstable")
                                           for row in reports.values()):
        return None
    eligible = [(name, row) for name, row in reports.items() if row["status"] == "complete"]
    if not eligible:
        return None
    return min(eligible, key=lambda pair: (pair[1]["best_validation_bpb"], pair[0]))[0]


def retrieval_pairs(validation):
    shuffled = list(validation)
    random.Random(SEED).shuffle(shuffled)
    return alternate_pairs(shuffled)


def retrieval(model, pairs, deadline):
    canonical = readouts(model, [pair["canonical"] for pair in pairs], DEVICE, deadline)
    alternate = readouts(model, [pair["alternate"] for pair in pairs], DEVICE, deadline)
    return {key: serialization_metrics(project(canonical[key]), project(alternate[key])) for key in READOUTS}


def training_pass(model, optimizer, lines, identity, epoch, total_bytes, warmup_bytes, deadline, *, ratios=RATIOS):
    model.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    stats = torch.zeros(5, device=DEVICE)
    pass_bytes = 0
    first_factor = None
    for step, records in enumerate(batches(lines, identity["batch_size"], SEED + epoch), start=1):
        if time.monotonic() >= deadline:
            raise TimeoutError("Training deadline reached during the pass")
        ids, targets, ends, longest = packed(records, DEVICE)
        pass_bytes += ids.numel() - len(records)
        factor = learning_rate_factor(total_bytes + pass_bytes, warmup_bytes)
        if first_factor is None:
            first_factor = factor
        for group, base_lr in zip(optimizer.param_groups, identity["group_rates"], strict=True):
            group["lr"] = base_lr * factor
        optimizer.zero_grad(set_to_none=True)
        logits, routes = forward(model, ids, ends, longest)
        losses = F.cross_entropy(logits.float(), targets, reduction="none")
        penalty = ratio_penalty(routes, ratios) if ratios else losses.new_zeros(())
        loss = losses.mean() + 0.03 * penalty
        loss.backward()
        # Do not perform an optimizer update on nonfinite gradients or loss.
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not bool(torch.isfinite(norm) & torch.isfinite(loss)):
            raise FloatingPointError(f"Nonfinite loss or gradient at pass {epoch}, update {step}")
        optimizer.step()
        stats += torch.stack(((losses.detach() * (targets < 256)).sum(), loss.detach(),
                              norm.detach(), penalty.detach(), norm.detach().gt(1).float()))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    nats, objective, norm, penalty, clipped = stats.tolist()
    return dict(pass_bytes=pass_bytes, pass_updates=step, train_bpb=nats / (pass_bytes * math.log(2)),
                train_objective_mean=objective / step, grad_norm_mean=norm / step,
                clipped_step_fraction=clipped / step, ratio_penalty_mean=penalty / step,
                pass_training_seconds=seconds, training_bytes_per_second=pass_bytes / seconds,
                first_base_lr=identity["base_lr"] * first_factor, last_base_lr=identity["base_lr"] * factor,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def calibrate(name, manifest, directory, deadline, commit):
    content = manifest.read_bytes()
    if hashlib.sha256(content).hexdigest() != MANIFEST_SHA:
        raise ValueError("The frozen ChEMBL 100K manifest is required")
    splits = json.loads(content)["splits"]
    training = [row["smiles"] for row in splits["train"]]
    validation = [row["smiles"] for row in splits["validation"]]
    pairs = retrieval_pairs(validation)
    warmup_bytes = sum(len(text.encode()) for text in training) // 2
    batch_size, rate = SETTINGS[name]
    torch.manual_seed(SEED)
    model = build_model("deep", DEVICE)
    model.init_weights()
    if parameter_count(model) != parameter_budget("deep"):
        raise RuntimeError("Model parameter count differs from the verified depth profile")
    optimizer = make_optimizer(model, 2, rate)
    identity = dict(configuration=name, model="deep", seed=SEED, manifest_sha256=MANIFEST_SHA,
                    batch_size=batch_size, base_lr=rate, group_rates=[g["lr"] for g in optimizer.param_groups],
                    parameters=parameter_count(model), warmup_bytes=warmup_bytes, soft_ratios=list(RATIOS),
                    training_molecules=len(training), validation_molecules=len(validation),
                    gpu=torch.cuda.get_device_name(),
                    validation_pairs_sha256=hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest())
    report_path = directory / "metrics.json"
    report = dict(identity=identity, history=[], status="running")
    write_json(report_path, report)
    commit()
    total_bytes = total_updates = 0
    total_seconds = 0.0
    best = math.inf
    worse = 0
    try:
        for epoch in range(1, PASSES + 1):
            row = training_pass(model, optimizer, training, identity, epoch, total_bytes, warmup_bytes, deadline)
            total_bytes += row["pass_bytes"]
            total_updates += row["pass_updates"]
            total_seconds += row["pass_training_seconds"]
            result = evaluate(model, validation, VALIDATION_BATCH, collect=True)
            bpb = result["bits_per_byte"]
            if not math.isfinite(bpb):
                raise FloatingPointError(f"Nonfinite validation BPB at pass {epoch}")
            row.update(pass_number=epoch, bytes=total_bytes, updates=total_updates, training_seconds=total_seconds,
                       validation_bpb=bpb, routing=result["stages"], chunk_examples=result["examples"],
                       validation_retrieval=retrieval(model, pairs, deadline))
            report["history"].append(row)
            worse = worse + 1 if bpb > best * 1.25 else 0
            if bpb < best:
                best = bpb
                report.update(best_pass=epoch, best_validation_bpb=bpb)
                checkpoint(directory / "best.pt", dict(identity=identity, epoch=epoch, model=model.state_dict()))
            checkpoint(directory / "latest.pt", dict(identity=identity, epoch=epoch, model=model.state_dict(),
                                                      optimizer=optimizer.state_dict(), report=report))
            write_json(report_path, report)
            commit()
            print(f"{name.upper()} pass {epoch}: {bpb:.4f} validation BPB at {total_updates} updates, "
                  f"{row['training_bytes_per_second']:.0f} bytes/s", flush=True)
            if worse == 2:
                raise FloatingPointError("Two consecutive validation losses exceeded 125% of the best")
    except FloatingPointError as error:
        report.update(status="unstable", stop_reason=str(error))
    except TimeoutError as error:
        report.update(status="deadline_reached", stop_reason=str(error))
    else:
        report["status"] = "complete"
    write_json(report_path, report)
    commit()
    return {key: report[key] for key in ("status", "best_pass", "best_validation_bpb") if key in report}
