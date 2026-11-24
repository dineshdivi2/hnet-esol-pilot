"""Bounded GPU timing and operator traces for the original ChEMBL 100K configurations."""

import gzip
import hashlib
import json
import random
import shutil
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from mol_reconstruction.data import write_json
from .continuation import MANIFEST_SHA, SETTINGS
from .corpus import packed
from .scale import RATIOS, SEED, WIDTH_SCALE
from .train import (DEVICE, create_model, fix_boundary_selection, forward, make_optimizer,
                    parameter_count, ratio_penalty, routing_modules)

SAMPLE = 1024
BATCH_SIZES = (32, 64, 128, 256, 512)
LAYOUTS = ("shuffled", "length_bucketed")
LENGTH_SUBSETS = ("short_only", "long_only")
TRACE_CASES = (("shuffled", 32), ("length_bucketed", 128), ("shuffled", 256))
PHASES = ("forward", "backward", "optimizer")
MODULE_LABELS = {
    "RoutingModule": "routing",
    "ChunkLayer": "compaction",
    "Mamba2Wrapper": "mamba",
    "CausalMHA": "attention",
    "DeChunkLayer": "dechunker",
}


def check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Profiler budget reached")


def make_workload(records, layout, batch_size):
    """Use the same sampled molecules in both layouts and across all controls."""
    sample = random.Random(SEED).sample(records, SAMPLE)
    if layout != "shuffled":
        sample.sort(key=lambda smiles: len(smiles.encode("utf-8")))
    if layout in LENGTH_SUBSETS:
        quarter = len(sample) // 4
        if len(sample[quarter - 1].encode()) >= len(sample[-quarter].encode()):
            raise ValueError("Sample cannot form disjoint short and long length ranges")
        sample = sample[:quarter] if layout == "short_only" else sample[-quarter:]
    return [sample[start:start + batch_size] for start in range(0, len(sample), batch_size)]


def initialize(name):
    depth, baseline_layers, strides = SETTINGS[name]
    torch.manual_seed(SEED)
    model = create_model(depth, baseline_layers, width_scale=WIDTH_SCALE)
    model.init_weights()
    model.train()
    if strides:
        for (_, module), stride in zip(routing_modules(model), strides, strict=True):
            module.register_forward_hook(partial(fix_boundary_selection, stride), with_kwargs=True)
    return model, make_optimizer(model, depth, 3e-4)


def training_step(model, optimizer, packed_rows, learned, timing=None, markers=False):
    """Use one optimizer update and mark phase boundaries without changing model code."""
    ids, targets, ends, longest = packed_rows
    optimizer.zero_grad(set_to_none=True)
    with timing("forward") if timing is not None else nullcontext():
        with torch.profiler.record_function("step::forward") if markers else nullcontext():
            logits, routes = forward(model, ids, ends, longest)
            loss = F.cross_entropy(logits.float(), targets)
            if learned:
                loss = loss + 0.03 * ratio_penalty(routes, RATIOS)
    with timing("backward") if timing is not None else nullcontext():
        with torch.profiler.record_function("step::backward") if markers else nullcontext():
            loss.backward()
    with timing("optimizer") if timing is not None else nullcontext():
        with torch.profiler.record_function("step::optimizer") if markers else nullcontext():
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()


class PhaseTimings:
    def __init__(self, phase_sync=False):
        self.phase_sync = phase_sync
        self.events = {name: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                       for name in PHASES}
        self.wall_ms = {}

    @contextmanager
    def phase(self, name):
        start, end = self.events[name]
        wall_start = time.perf_counter()
        start.record()
        yield
        end.record()
        if self.phase_sync:
            end.synchronize()
        self.wall_ms[name] = (time.perf_counter() - wall_start) * 1000

    def cuda_ms(self):
        return {name: start.elapsed_time(end) for name, (start, end) in self.events.items()}


def run_case(name, workload, deadline, *, initializer=initialize, warm_passes=1,
             measured_passes=1, use_ratio_penalty=None):
    model, optimizer = initializer(name)
    learned = name == "learned" if use_ratio_penalty is None else use_ratio_penalty
    torch.cuda.synchronize()
    packing_start = time.perf_counter()
    data = [packed(batch, DEVICE) for batch in workload]
    torch.cuda.synchronize()
    packing_ms = (time.perf_counter() - packing_start) * 1000
    for _ in range(warm_passes):
        for item in data:
            check_deadline(deadline)
            training_step(model, optimizer, item, learned)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    observations = []
    for sample, item in zip(workload * measured_passes, data * measured_passes, strict=True):
        check_deadline(deadline)
        timer = PhaseTimings()
        total_start = time.perf_counter()
        training_step(model, optimizer, item, learned, timing=timer.phase)
        torch.cuda.synchronize()
        observations.append({
            "wall_ms": (time.perf_counter() - total_start) * 1000,
            "cuda_ms": timer.cuda_ms(),
            "host_enqueue_ms": timer.wall_ms,
            "source_bytes": item[0].numel() - len(sample),
            "packed_positions": item[0].numel(),
            "longest_sequence": item[-1],
            "shortest_sequence": min(len(text.encode("utf-8")) + 1 for text in sample),
        })
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    # An extra representative step separates handoff/synchronization effects from
    # host enqueue time without introducing per-phase fences into throughput timing.
    representative = sorted(data, key=lambda item: item[0].numel())[len(data) // 2]
    timer = PhaseTimings(phase_sync=True)
    training_step(model, optimizer, representative, learned, timing=timer.phase)
    source_bytes = sum(row["source_bytes"] for row in observations)
    elapsed = sum(row["wall_ms"] for row in observations)
    return {
        "parameters": parameter_count(model),
        "source_bytes": source_bytes,
        "packed_positions": sum(row["packed_positions"] for row in observations),
        "batches": len(observations),
        "molecules": sum(map(len, workload)) * measured_passes,
        "bytes_per_second": source_bytes * 1000 / elapsed,
        "synchronized_wall_total_ms": elapsed,
        "packing_and_device_transfer_wall_ms": packing_ms,
        "median_step_wall_ms": median(row["wall_ms"] for row in observations),
        "median_phase_cuda_ms": {key: median(row["cuda_ms"][key] for row in observations) for key in PHASES},
        "median_phase_host_enqueue_ms": {
            key: median(row["host_enqueue_ms"][key] for row in observations) for key in PHASES
        },
        "phase_sync_wall_ms_diagnostic": timer.wall_ms,
        "phase_sync_cuda_ms_diagnostic": timer.cuda_ms(),
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "batch_observations": observations,
    }


@contextmanager
def label_modules(model):
    """Profiler-only forward spans for the specific upstream components."""
    handles, active = [], defaultdict(list)

    def begin(key, label, module, inputs):
        marker = torch.profiler.record_function(f"component::{label}::{key}")
        marker.__enter__()
        active[key].append(marker)

    def finish(key, module, inputs, output):
        if active[key]:
            active[key].pop().__exit__(None, None, None)

    try:
        for key, module in model.named_modules():
            label = MODULE_LABELS.get(type(module).__name__)
            if label is not None:
                handles.append(module.register_forward_pre_hook(partial(begin, key, label)))
                handles.append(module.register_forward_hook(partial(finish, key), always_call=True))
        yield
    finally:
        for handle in handles:
            handle.remove()
        for markers in reversed(list(active.values())):
            for marker in reversed(markers):
                marker.__exit__(None, None, None)


def summarize_trace(profiler):
    events = []
    for event in profiler.key_averages():
        events.append({
            "name": event.key, "calls": event.count,
            "cpu_self_us": event.self_cpu_time_total, "cpu_total_us": event.cpu_time_total,
            "cuda_self_us": getattr(event, "self_device_time_total", 0),
            "cuda_total_us": getattr(event, "device_time_total", 0),
        })
    sync_terms = ("sync", "memcpy", "memset", "launch", "aten::item", "scalar_dense", "nonzero",
                  "repeat_interleave", "aten::index")
    return {
        "top_cpu_operators": sorted(events, key=lambda row: -row["cpu_self_us"])[:25],
        "top_cuda_operators": sorted(events, key=lambda row: -row["cuda_self_us"])[:25],
        "component_and_phase_spans": [row for row in events if row["name"].startswith(("component::", "step::"))],
        "synchronization_launch_and_dynamic_shape_operators": [
            row for row in events if any(term in row["name"].lower() for term in sync_terms)
        ],
    }


def cuda_activity(trace):
    """Estimate the union of GPU activity intervals within the recorded step."""
    complete = [event for event in trace["traceEvents"] if event.get("ph") == "X"]
    step = next(event for event in complete if event.get("name") == "step::whole_training_step")
    start, end = step["ts"], step["ts"] + step["dur"]
    gpu_events = {"kernel", "gpu_memcpy", "gpu_memset"}
    intervals = sorted((max(start, event["ts"]), min(end, event["ts"] + event["dur"]))
                       for event in complete if event.get("cat") in gpu_events)
    cursor = start
    busy = 0
    for left, right in intervals:
        if right > max(left, cursor):
            busy += right - max(left, cursor)
            cursor = right
    return dict(step_wall_us=step["dur"], gpu_activity_union_us=busy,
                gpu_activity_fraction=busy / step["dur"], gpu_event_categories=sorted(gpu_events),
                method="Kineto timeline union of kernel and transfer intervals, not hardware occupancy")


def trace_case(name, workload, directory, layout, batch_size, deadline):
    model, optimizer = initialize(name)
    sample = sorted(workload, key=lambda batch: sum(len(text) for text in batch))[len(workload) // 2]
    data = packed(sample, DEVICE)
    learned = name == "learned"
    for _ in range(2):
        check_deadline(deadline)
        training_step(model, optimizer, data, learned)
    torch.cuda.synchronize()
    activities = (torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as profiler, label_modules(model):
        with torch.profiler.record_function("step::whole_training_step"):
            training_step(model, optimizer, data, learned, markers=True)
            with torch.profiler.record_function("step::final_synchronize"):
                torch.cuda.synchronize()
    filename = f"{name}-{layout}-{batch_size}.trace.json.gz"
    with TemporaryDirectory() as scratch:
        raw = Path(scratch) / "trace.json"
        profiler.export_chrome_trace(str(raw))
        activity = cuda_activity(json.loads(raw.read_text(encoding="utf-8")))
        output = directory / filename
        with raw.open("rb") as source, gzip.open(output, "wb", compresslevel=4) as destination:
            shutil.copyfileobj(source, destination)
    result = summarize_trace(profiler)
    result.update(trace=filename, trace_compressed_bytes=output.stat().st_size, profiler_cuda_activity=activity,
                  source_bytes=data[0].numel() - len(sample), packed_positions=data[0].numel(),
                  longest_sequence=data[-1])
    return result


def profile(manifest, directory, deadline, commit):
    raw = Path(manifest).read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Expected the exact ChEMBL 100K training manifest")
    records = [entry["smiles"] for entry in json.loads(raw)["splits"]["train"]]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    report = dict(
        manifest_sha256=MANIFEST_SHA, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
        total_device_memory_bytes=torch.cuda.get_device_properties(DEVICE).total_memory,
        seed=SEED, width_scale=WIDTH_SCALE, sample_molecules=SAMPLE, batch_sizes=BATCH_SIZES,
        layout_descriptions={"shuffled": "fixed-seed random molecule order",
                             "length_bucketed": "same molecules grouped by natural SMILES byte length",
                             "short_only": "shortest quartile of the sampled molecules by SMILES byte length",
                             "long_only": "longest quartile of the sampled molecules by SMILES byte length"},
        timing_scope="one warmed pass over fixed, prepacked CUDA batches, one whole-step sync per batch",
        cuda_event_scope="stream elapsed time from CUDA events, not a hardware occupancy measurement",
        trace_scope="separate one-step CPU/CUDA traces, with explicit profiling-only forward module spans",
        timing_cases=[], trace_cases=[],
    )
    output = directory / "profiling.json"
    try:
        for layout in LAYOUTS + LENGTH_SUBSETS:
            for batch_size in BATCH_SIZES if layout in LAYOUTS else (128, 256):
                workload = make_workload(records, layout, batch_size)
                for name in SETTINGS:
                    check_deadline(deadline)
                    case = dict(model=name, layout=layout, batch_size=batch_size)
                    torch.cuda.empty_cache()
                    try:
                        case.update(run_case(name, workload, deadline))
                    except torch.OutOfMemoryError:
                        case["status"] = "cuda_out_of_memory"
                    report["timing_cases"].append(case)
                    print(f"profile {name} {layout} batch {batch_size}: "
                          f"{case.get('bytes_per_second', case.get('status'))}", flush=True)
                    write_json(output, report)
                commit()
        for layout, batch_size in TRACE_CASES:
            workload = make_workload(records, layout, batch_size)
            for name in SETTINGS:
                check_deadline(deadline)
                torch.cuda.empty_cache()
                case = dict(model=name, layout=layout, batch_size=batch_size)
                try:
                    case.update(trace_case(name, workload, directory, layout, batch_size, deadline))
                except torch.OutOfMemoryError:
                    case["status"] = "cuda_out_of_memory"
                report["trace_cases"].append(case)
                write_json(output, report)
                commit()
    except TimeoutError:
        report["status"] = "deadline_reached"
    else:
        report["status"] = "complete"
    write_json(output, report)
    commit()
    return {key: report[key] for key in ("gpu", "status", "sample_molecules")} | {
        "timing_cases": len(report["timing_cases"]), "trace_cases": len(report["trace_cases"]),
    }
