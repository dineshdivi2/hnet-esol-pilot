"""Compare original H-Net routing policies at matched accelerator training time."""

import hashlib
import json
import time
from functools import partial
from itertools import count, islice

import torch
from torch.nn import functional as F

from mol_reconstruction.data import write_json
from .corpus import batches, packed
from .train import (
    DEVICE, checkpoint, create_model, evaluate, fix_boundary_selection, forward,
    make_optimizer, matched_depth, parameter_count, ratio_penalty, routing_modules, smoke_check,
)

RATIOS = (2, 3)
WIDTH_SCALE = 3
SEED = 17
BATCH_SIZE = 32
SECONDS_PER_MODEL = 1200


def calibrate_strides(lengths, stages):
    strides = []
    for stage in stages:
        target = stage["output_positions"]

        def count_positions(stride):
            return sum(1 + (length - 1) * 1000 // stride for length in lengths)

        low, high = 1000, 256001
        while low < high:
            mid = (low + high) // 2
            if count_positions(mid) > target:
                low = mid + 1
            else:
                high = mid
        stride = min((max(1000, low - 1), low), key=lambda value: abs(count_positions(value) - target))
        strides.append(stride)
        lengths = [1 + (length - 1) * 1000 // stride for length in lengths]
    return strides


def training_batches(records):
    for epoch in count(1):
        yield from batches(records, BATCH_SIZE, SEED + epoch)


def timed_train(name, rows, directory, deadline, commit, baseline_layers=2, strides=()):
    depth = 0 if name == "uncompressed" else 2
    ratios = RATIOS if depth else ()
    torch.manual_seed(SEED)
    model = create_model(depth, baseline_layers, width_scale=WIDTH_SCALE)
    model.init_weights()
    if strides:
        for (_, module), stride in zip(routing_modules(model), strides, strict=True):
            module.register_forward_hook(partial(fix_boundary_selection, stride), with_kwargs=True)
    optimizer = make_optimizer(model, depth, 3e-4)
    startup = smoke_check(model, ratios, rows["train"][:32] if depth else None)
    print(f"{name} startup passed with {parameter_count(model):,} parameters", flush=True)
    history = []
    elapsed = 0.0
    molecules = raw_bytes = steps = peak = 0
    opening = None
    stream = training_batches(rows["train"])
    for target in range(300, SECONDS_PER_MODEL + 1, 300):
        model.train()
        while elapsed < target:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Shared runtime deadline reached in {name}.")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for lines in islice(stream, 16):
                ids, labels, ends, longest = packed(lines, DEVICE)
                optimizer.zero_grad(set_to_none=True)
                logits, routes = forward(model, ids, ends, longest)
                loss = F.cross_entropy(logits.float(), labels)
                if name == "learned":
                    loss = loss + 0.03 * ratio_penalty(routes, ratios)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                raw_bytes += ids.numel() - len(lines)
                molecules += len(lines)
                steps += 1
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            peak = max(peak, torch.cuda.max_memory_allocated())
            if opening is None and molecules >= 10_000:
                opening = dict(molecules=molecules, bytes=raw_bytes, seconds=elapsed,
                               bytes_per_second=raw_bytes / elapsed)
                print(f"{name} first 10K throughput: {opening['bytes_per_second']:,.0f} bytes/s", flush=True)
        validation = evaluate(model, rows["validation"], BATCH_SIZE, collect=True)
        history.append(dict(target_seconds=target, training_seconds=elapsed, steps=steps,
                            molecules=molecules, bytes=raw_bytes, peak_gpu_bytes=peak, validation=validation))
        report = dict(gpu=torch.cuda.get_device_name(), name=name, parameters=parameter_count(model),
                      batch_size=BATCH_SIZE, seed=SEED, baseline_layers=baseline_layers,
                      width_scale=WIDTH_SCALE, soft_ratios=list(ratios) if name == "learned" else [],
                      fixed_strides_milli=list(strides), startup=startup, opening_throughput=opening,
                      history=history)
        checkpoint(directory / f"{name}.pt", dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                                  steps=steps, bytes=raw_bytes, training_seconds=elapsed))
        write_json(directory / f"{name}.json", report)
        commit()
        print(f"{name} at {elapsed:.1f}s: {validation['bits_per_byte']:.4f} BPB, {raw_bytes:,} bytes", flush=True)
    if name == "learned":
        sample = rows["train"][:2048]
        calibration = evaluate(model, sample, BATCH_SIZE, collect=True)
        return report, calibrate_strides([len(text.encode("utf-8")) + 1 for text in sample],
                                         calibration["stages"])
    return report, []


def compare(manifest, directory, deadline, commit):
    identity = hashlib.sha256(manifest.read_bytes()).hexdigest()
    source = json.loads(manifest.read_text(encoding="utf-8"))
    rows = {key: [row["smiles"] for row in value] for key, value in source["splits"].items()}
    if len(rows["train"]) != 100_000 or len(rows["validation"]) != 4096:
        raise ValueError("Expected the declared 100K ChEMBL training subset.")
    baseline_layers = matched_depth(2, WIDTH_SCALE)
    learned, strides = timed_train("learned", rows, directory, deadline, commit)
    fixed, _ = timed_train("fixed", rows, directory, deadline, commit, strides=strides)
    byte, _ = timed_train("uncompressed", rows, directory, deadline, commit, baseline_layers)
    report = dict(manifest_sha256=identity, source=source["source"], dataset=source["limits"],
                  learned=learned, fixed=fixed, uncompressed=byte)
    write_json(directory / "comparison.json", report)
    commit()
    return {name: {"parameters": run["parameters"], "final": run["history"][-1]["validation"]["bits_per_byte"]}
            for name, run in (("learned", learned), ("fixed", fixed), ("uncompressed", byte))}
