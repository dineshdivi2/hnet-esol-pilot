"""Depth-only and full-depth H-Net diagnostics on the unchanged 100K corpus."""

import hashlib
import json
import re
from pathlib import Path

import torch

from mol_reconstruction.data import write_json
from .continuation import MANIFEST_SHA
from .corpus import VOCAB
from .profile_scale import check_deadline, make_workload, run_case
from .scale import SEED
from .train import DEVICE, config_for, make_optimizer, parameter_count

LAYOUTS = {
    "shallow": ["m1", ["T1m1", ["T2"], "m1T1"], "m1"],
    "inner8": ["m1", ["T1m1", ["T8"], "m1T1"], "m1"],
    "deep": ["m2", ["T1m2", ["T8"], "m2T1"], "m2"],
    "byte": ["T12"],
}
WIDTHS = (384, 384, 576)
HIDDEN = (0, 768, 1152)
BYTE_HIDDEN = 1408
BATCHES = (256, 512, 1024)


def architecture_dimensions(name):
    return ((WIDTHS[-1],), (BYTE_HIDDEN,)) if name == "byte" else (WIDTHS, HIDDEN)


def parameter_budget(name):
    """Count the pinned upstream modules without importing CUDA extensions."""
    widths, hidden = architecture_dimensions(name)

    def stack(spec, width, ff):
        inner = width * 4
        heads = inner // 64
        mamba = width * (3 * inner + 256 + heads) + 5 * (inner + 256) + 3 * heads + inner + width
        attention = 4 * width**2 + width
        return width + sum(int(count) * ((mamba if layer.lower() == "m" else attention)
                                         + (3 * width * ff + width if layer.isupper() else 0))
                           for layer, count in re.findall(r"([mMtT])(\d+)", spec))

    def level(layout, depth=0):
        width = widths[depth]
        count = max(0, width - widths[depth - 1]) if depth else 0
        count += sum(stack(part, width, hidden[depth]) for part in layout if isinstance(part, str))
        if len(layout) == 3:
            count += 3 * width**2 + width + level(layout[1], depth + 1)
        return count

    return 2 * VOCAB * widths[0] + level(LAYOUTS[name])


def build_model(name, device):
    from hnet.models.mixer_seq import HNetForCausalLM

    depth = 0 if name == "byte" else 2
    config = config_for(depth, width_scale=3)
    config.arch_layout = LAYOUTS[name]
    widths, hidden = architecture_dimensions(name)
    config.d_model = list(widths)
    config.d_intermediate = list(hidden)
    return HNetForCausalLM(config, device=device, dtype=torch.float32)


def initialize(name):
    torch.manual_seed(SEED)
    model = build_model(name, DEVICE)
    model.init_weights()
    model.train()
    return model, make_optimizer(model, 0 if name == "byte" else 2, 3e-4)


def profile_depths(manifest, directory, deadline, commit):
    raw = Path(manifest).read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Expected the frozen ChEMBL 100K manifest.")
    records = [entry["smiles"] for entry in json.loads(raw)["splits"]["train"]]
    parameters = {}
    for name in LAYOUTS:
        check_deadline(deadline)
        count = parameter_count(build_model(name, "cpu"))
        if count != parameter_budget(name):
            raise RuntimeError(f"CPU parameter count disagrees with {name}'s budget.")
        parameters[name] = count
    output = directory / "depth-profile.json"
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), manifest_sha256=MANIFEST_SHA,
                  seed=SEED, soft_ratios=[2, 3], layouts=LAYOUTS, parameters=parameters,
                  timing="fixed-seed shuffled prepacked batches; 2 warm and 3 measured passes",
                  cases=[])
    write_json(output, report)
    commit()
    try:
        for batch_size in BATCHES:
            workload = make_workload(records, "shuffled", batch_size)
            for name in LAYOUTS:
                check_deadline(deadline)
                torch.cuda.empty_cache()
                case = dict(model=name, batch_size=batch_size)
                try:
                    case.update(run_case(name, workload, deadline, initializer=initialize, warm_passes=2,
                                         measured_passes=3, use_ratio_penalty=name != "byte"))
                except torch.OutOfMemoryError:
                    case["status"] = "cuda_out_of_memory"
                report["cases"].append(case)
                write_json(output, report)
                commit()
                print(f"{name} batch {batch_size}: {case.get('bytes_per_second', case.get('status'))}", flush=True)
    except TimeoutError:
        report["status"] = "deadline_reached"
    else:
        report["status"] = "complete"
    write_json(output, report)
    commit()
    return {"output": str(output), "status": report["status"], "cases": len(report["cases"])}
