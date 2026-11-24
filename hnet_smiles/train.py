"""Run the released 2025 H-Net on packed SMILES bytes without replacing its kernels."""

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from mol_reconstruction.data import dataset_sources, write_json
from .corpus import VOCAB, batches, manifest, packed

UPSTREAM = "3673fe1217ebeb0d1438c7c71d58d32bdd190ec2"
PRESETS = {"one_2": (2,), "one_3": (3,), "one_4": (4,), "two_23": (2, 3), "two_32": (3, 2)}
FIXED_VARIANT = "two_fixed"
FIXED_STRIDES_MILLI = (2121, 3134)
DEVICE = torch.device("cuda")


def config_for(depth, baseline_layers=2, width_scale=1):
    from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig

    layouts = ([f"T{baseline_layers}"], ["m1", ["T2"], "m1"],
               ["m1", ["T1m1", ["T2"], "m1T1"], "m1"])
    # At width 128, expansion 4 gives Mamba eight heads and a projection
    # stride divisible by eight, required by causal-conv1d for packed seq_idx.
    return HNetConfig(arch_layout=layouts[depth],
                      d_model=[128 * width_scale] * depth + [192 * width_scale],
                      d_intermediate=([0] + [256 * width_scale])[:depth] + [384 * width_scale],
                      vocab_size=VOCAB,
                      ssm_cfg=SSMConfig(expand=4), attn_cfg=AttnConfig(
                          num_heads=[4 * width_scale] * (depth + 1), rotary_emb_dim=[32] * (depth + 1),
                          window_size=[1023] * depth + [-1]))


def create_model(depth, baseline_layers=2, device=DEVICE, width_scale=1):
    from hnet.models.mixer_seq import HNetForCausalLM

    return HNetForCausalLM(config_for(depth, baseline_layers, width_scale), device=device, dtype=torch.float32)


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def matched_depth(hierarchy_depth, width_scale=1):
    target = parameter_count(create_model(hierarchy_depth, device="cpu", width_scale=width_scale))
    candidates = [(depth, parameter_count(create_model(0, depth, device="cpu", width_scale=width_scale)))
                  for depth in range(1, 9)]
    return min(candidates, key=lambda item: abs(item[1] - target))[0]


def forward(model, ids, ends, max_length):
    # This is the public wrapper's packed path with unequal record lengths supplied explicitly.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features = model.embeddings(ids)
        encoded, routes = model.backbone(features, cu_seqlens=ends, max_seqlen=max_length)
        return model.lm_head(encoded), routes


def ratio_penalty(routes, ratios):
    if len(routes) != len(ratios):
        raise ValueError("One ratio target is required for each upstream routing stage.")
    total = 0
    for route, target in zip(routes, ratios):
        actual = route.boundary_mask.float().mean()
        soft = route.boundary_prob[..., 1].float().mean()
        total += target / (target - 1) * ((target - 1) * actual * soft + (1 - actual) * (1 - soft))
    return total


def routing_modules(model):
    modules = [(key, module) for key, module in model.named_modules()
               if key.rsplit(".", 1)[-1] == "routing_module"]
    return sorted(modules, key=lambda item: item[0].count("."))


def fixed_boundary_mask(ends, positions, stride_milli):
    """Spread cuts evenly using only the position since the start of each molecule."""
    starts = torch.repeat_interleave(ends[:-1], ends.diff().long(), output_size=positions)
    offset = torch.arange(positions, device=ends.device) - starts
    return (offset == 0) | (offset * 1000 // stride_milli != (offset - 1) * 1000 // stride_milli)


def fix_boundary_selection(stride_milli, module, args, kwargs, output):
    # Keep the original differentiable confidences and dechunker. Only the retained
    # positions switch from content-dependent decisions to the fixed schedule.
    output.boundary_mask = fixed_boundary_mask(kwargs["cu_seqlens"], args[0].shape[0], stride_milli)
    return output


def trace(records, routes):
    """Map every retained chunk start at every stage back to its original byte offset."""
    lengths = [len(text.encode("utf-8")) + 1 for text in records]
    starts = list(range(sum(lengths)))
    stage_points = []
    for route in routes:
        mask = route.boundary_mask.flatten().detach().cpu().tolist()
        if len(mask) != len(starts):
            raise RuntimeError("Upstream router output is incompatible with packed offsets.")
        starts = [start for start, keep in zip(starts, mask) if keep]
        stage_points.append(set(starts))
    cursor = 0
    for length in lengths:
        yield [[i for i in range(length) if cursor + i in points] for points in stage_points]
        cursor += length


@torch.no_grad()
def evaluate(model, records, batch_size, collect, boundary_rows=None):
    model.eval()
    nats, raw_bytes = 0.0, 0
    examples, summaries = [], []
    for rows in batches(records, batch_size):
        ids, targets, ends, length = packed(rows, DEVICE)
        logits, routes = forward(model, ids, ends, length)
        losses = F.cross_entropy(logits.float(), targets, reduction="none")
        single_bytes = targets < 256
        nats += float(losses[single_bytes].sum())
        raw_bytes += sum(len(text.encode("utf-8")) for text in rows)
        if not collect:
            continue
        if not summaries:
            summaries = [{"input_positions": 0, "output_positions": 0, "span_histogram": Counter(),
                          "chunks_per_molecule": Counter()} for _ in routes]
        for text, boundaries in zip(rows, trace(rows, routes)):
            if boundary_rows is not None:
                boundary_rows.append({"smiles": text, "starts_including_bos": boundaries})
            length = len(text.encode("utf-8")) + 1
            previous = length
            for starts, summary in zip(boundaries, summaries):
                if not starts or starts[0] != 0:
                    raise RuntimeError("A molecule-start boundary was lost.")
                summary["input_positions"] += previous
                summary["output_positions"] += len(starts)
                summary["chunks_per_molecule"][len(starts)] += 1
                # Position 0 is BOS, which defines the record boundary and is not a SMILES byte.
                summary["span_histogram"].update(end - max(start, 1)
                                                 for start, end in zip(starts, starts[1:] + [length]))
                previous = len(starts)
            if len(examples) < 12:
                examples.append({"smiles": text, "stages": [
                    {"byte_boundaries": [start - 1 for start in starts if start > 0],
                     "chunks": " | ".join(text.encode("utf-8")[max(a, 1) - 1:b - 1].decode(errors="backslashreplace")
                                          for a, b in zip(starts, starts[1:] + [length]) if b > 1)}
                    for starts in boundaries]})
    for summary in summaries:
        summary["effective_compression"] = summary["input_positions"] / summary["output_positions"]
        summary["source_bytes_per_chunk"] = raw_bytes / summary["output_positions"]
    return {"bits_per_byte": nats / (raw_bytes * math.log(2)), "byte_cross_entropy": nats / raw_bytes,
            "bytes_scored": raw_bytes, "stages": summaries, "examples": examples}


def smoke_check(model, ratios, gradient_records=None):
    model.eval()
    first = ["CC(=O)O", "CCO"]
    second = ["CC(=N)N", "NCC"]
    ids, labels, ends, length = packed(first, DEVICE)
    logits, routes = forward(model, ids, ends, length)
    altered_ids, _, altered_ends, altered_length = packed(second, DEVICE)
    changed, _ = forward(model, altered_ids, altered_ends, altered_length)
    torch.testing.assert_close(logits[:5].float(), changed[:5].float(), atol=0.04, rtol=0.04)
    neighbor_ids, _, neighbor_ends, neighbor_length = packed([second[0], first[1]], DEVICE)
    neighbor, _ = forward(model, neighbor_ids, neighbor_ends, neighbor_length)
    second_start = len(first[0]) + 1
    torch.testing.assert_close(logits[second_start:].float(), neighbor[second_start:].float(), atol=0.04, rtol=0.04)
    if len(routes) != len(ratios):
        raise RuntimeError("Unexpected number of routing stages.")
    # The language-model loss alone must reach the router through the original STE path.
    # Use a diverse batch for deeper routers, which operate on fewer positions.
    if gradient_records is not None:
        ids, labels, ends, length = packed(gradient_records, DEVICE)
        logits, _ = forward(model, ids, ends, length)
    loss = F.cross_entropy(logits.float(), labels)
    loss.backward()
    routers = routing_modules(model)
    if len(routers) != len(ratios):
        raise RuntimeError("Unexpected number of upstream router modules.")
    norms = []
    for stage, (key, module) in enumerate(routers, start=1):
        gradients = [p.grad for p in module.parameters()]
        finite = gradients and all(grad is not None and torch.isfinite(grad).all() for grad in gradients)
        norm = sum(float(grad.abs().sum()) for grad in gradients) if finite else 0.0
        if norm <= 0 or not math.isfinite(norm):
            raise RuntimeError(f"Causal byte loss did not reach stage {stage} ({key}).")
        norms.append(norm)
    model.zero_grad(set_to_none=True)
    return {"router_gradient_l1": sum(norms), "router_gradient_l1_by_stage": norms,
            "causal_prefix": True, "packed_record_isolation": True}


def checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def make_optimizer(model, depth, learning_rate):
    multiplier = (3.0, 1.7, 0.9)[-depth - 1:]
    model.apply_lr_multiplier(list(multiplier))
    groups = {}
    for parameter in model.parameters():
        settings = getattr(parameter, "_optim", {})
        key = (learning_rate * settings.get("lr_multiplier", 1.0), settings.get("weight_decay", 0.1))
        groups.setdefault(key, []).append(parameter)
    return torch.optim.AdamW([{"params": values, "lr": key[0], "weight_decay": key[1]}
                             for key, values in groups.items()])


def train_variant(name, ratios, baseline_layers, rows, args, corpus_hash, on_progress=None, deadline=None):
    from dataclasses import asdict

    torch.manual_seed(args.seed)
    model = create_model(len(ratios), baseline_layers)
    model.init_weights()
    fixed = name == FIXED_VARIANT
    if fixed:
        for (_, module), stride in zip(routing_modules(model), FIXED_STRIDES_MILLI, strict=True):
            module.register_forward_hook(partial(fix_boundary_selection, stride), with_kwargs=True)
    optimizer = make_optimizer(model, len(ratios), args.learning_rate)
    identity = dict(upstream=UPSTREAM, variant=name, ratios=list(ratios), config=asdict(model.config),
                    seed=args.seed, batch_size=args.batch_size, learning_rate=args.learning_rate,
                    corpus_sha256=corpus_hash, torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    if fixed:
        identity["fixed_strides_milli"] = list(FIXED_STRIDES_MILLI)
    path = args.output / (name + ".pt")
    state = {"identity": identity, "epoch": 0, "best_bpb": float("inf"), "best": None, "history": []}
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["epoch"] > args.epochs:
            raise ValueError(f"Checkpoint configuration mismatch: {path}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    resumed_from = state["epoch"]
    gradient_records = next(batches(rows["train"], 32, args.seed)) if len(ratios) > 1 else None
    smoke = smoke_check(model, ratios, gradient_records)
    if args.epoch_diagnostics:
        write_json(args.output / f"{name}-startup.json", smoke)
        print(f"{name} startup checks: {smoke}", flush=True)
        if on_progress:
            on_progress()
    stop_reason = "epoch_limit"
    for epoch in range(state["epoch"] + 1, args.epochs + 1):
        model.train()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        seen = 0
        for lines in batches(rows["train"], args.batch_size, args.seed + epoch):
            if deadline is not None and time.monotonic() >= deadline:
                stop_reason = "time_limit"
                break
            ids, labels, ends, length = packed(lines, DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits, routes = forward(model, ids, ends, length)
            loss = F.cross_entropy(logits.float(), labels)
            if ratios and not fixed:
                loss = loss + 0.03 * ratio_penalty(routes, ratios)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            seen += ids.numel() - len(lines)
        if stop_reason == "time_limit":
            break
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        boundary_rows = [] if args.epoch_diagnostics else None
        valid = evaluate(model, rows["validation"], args.batch_size,
                         collect=args.epoch_diagnostics, boundary_rows=boundary_rows)
        state["history"].append(dict(epoch=epoch, seconds=elapsed, bytes=seen, bytes_per_second=seen / elapsed,
                                     peak_gpu_bytes=peak, validation_bpb=valid["bits_per_byte"]))
        if valid["bits_per_byte"] < state["best_bpb"]:
            state.update(best_bpb=valid["bits_per_byte"], best_epoch=epoch,
                         best={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        state.update(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict())
        checkpoint(path, state)
        if args.epoch_diagnostics:
            state_metrics = {"epoch": epoch, "history": state["history"], "validation": valid,
                             "boundaries": boundary_rows}
            write_json(args.output / f"{name}-epoch-{epoch}.json", state_metrics)
        if on_progress:
            on_progress()
        print(f"{name} epoch {epoch}: {valid['bits_per_byte']:.4f} validation BPB", flush=True)
    if state["best"] is None:
        raise RuntimeError("Training stopped before completing an epoch.")
    model.load_state_dict(state["best"])
    report = dict(identity=identity, parameters=parameter_count(model), history=state["history"],
                  best_epoch=state["best_epoch"], resumed_from_epoch=resumed_from, smoke=smoke,
                  stop_reason=stop_reason,
                  validation=evaluate(model, rows["validation"], args.batch_size, True))
    if args.test:
        report["test"] = evaluate(model, rows["test"], args.batch_size, True)
    write_json(args.output / (name + ".json"), report)


def main(argv=None, *, on_progress=None, deadline=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("hnet-smiles-run"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="Limit each scaffold split after deterministic shuffling.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--variants", nargs="+", default=["byte_1", "one_2", "one_3", "one_4", "byte_2", "two_23", "two_32"],
                        choices=["byte_1", "byte_2", *PRESETS, FIXED_VARIANT])
    parser.add_argument("--test", action="store_true", help="Score the held-out test split after choosing the protocol.")
    parser.add_argument("--epoch-diagnostics", action="store_true", help="Save full validation boundary traces per epoch.")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.limit < 0 or args.learning_rate <= 0:
        parser.error("Invalid epochs, batch size, limit or learning rate.")
    args.output.mkdir(parents=True, exist_ok=True)
    prepared = args.output / "manifest.json"
    if not prepared.exists():
        write_json(prepared, manifest(dataset_sources(args.data_dir)))
    source = json.loads(prepared.read_text(encoding="utf-8"))
    rows = {split: [row["smiles"] for row in values] for split, values in source["splits"].items()}
    if args.limit:
        for split, values in rows.items():
            random.Random(args.seed).shuffle(values)
            rows[split] = values[:args.limit]
    corpus_hash = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    print({split: {"molecules": len(values), "bytes": sum(len(text.encode("utf-8")) for text in values)}
           for split, values in rows.items()}, flush=True)
    if args.prepare_only:
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        parser.error("The pinned upstream kernels require an available Ampere-or-newer GPU for this run.")
    if not args.upstream:
        parser.error("Supply the pinned upstream checkout with --upstream.")
    revision = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(["git", "-C", str(args.upstream), "status", "--porcelain", "--untracked-files=no"],
                                      text=True).strip()
    if revision != UPSTREAM or changed:
        parser.error("Expected a clean checkout of the pinned upstream commit.")
    sys.path.insert(0, str(args.upstream.resolve()))
    for variant in args.variants:
        baseline_layers = matched_depth(int(variant[-1])) if variant.startswith("byte_") else 2
        ratios = PRESETS["two_23"] if variant == FIXED_VARIANT else PRESETS.get(variant, ())
        train_variant(variant, ratios, baseline_layers, rows, args, corpus_hash,
                      on_progress=on_progress, deadline=deadline)


if __name__ == "__main__":
    main()
