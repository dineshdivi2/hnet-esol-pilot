"""Score frozen 1M-pretrained representations under a common readout budget."""

import gzip
import json
from contextlib import ExitStack
from functools import partial

import torch
from torch.nn import functional as F

from mol_reconstruction.data import write_json
from .architectures import build_model
from .corpus import SPLITS, batches, packed
from .downstream import ENCODE_BATCH, PROBE_STEPS, assert_budget, serialization_metrics, sha256
from .hierarchical_probe import PROBE_WIDTH, fit_head, pooled_mean, project, readouts
from .million_pretraining import FULL_SHA
from .structure_retrieval import histogram_score, queries_for, score_queries
from .train import DEVICE, fix_boundary_selection, routing_modules

COMMON = ("final_byte", "mean_final", "multiscale_mean")
BYTE_LAYERS = (2, 5, 8)


@torch.no_grad()
def byte_readouts(model, records, deadline, *, native=False):
    model.eval()
    values = {key: [] for key in (*COMMON, "layer_3_mean", "layer_6_mean", "layer_9_mean")}
    layers = model.backbone.main_network.layers
    offsets = None
    means = {}

    def capture(key, _module, _inputs, result):
        hidden, residual = result
        states = hidden.float() + residual.float() if residual is not None else hidden.float()
        means[key] = pooled_mean(states, offsets)

    with ExitStack() as hooks:
        for index in BYTE_LAYERS:
            hook = layers[index].register_forward_hook(partial(capture, f"layer_{index + 1}_mean"))
            hooks.callback(hook.remove)
        for batch in batches(records, ENCODE_BATCH):
            assert_budget(deadline)
            ids, _, offsets, longest = packed(batch, DEVICE)
            means.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output, _ = model.backbone(model.embeddings(ids), cu_seqlens=offsets, max_seqlen=longest)
            means["final_byte"] = output[(offsets[1:] - 1).long()].float()
            means["mean_final"] = pooled_mean(output, offsets)
            components = [means[f"layer_{i + 1}_mean"] for i in BYTE_LAYERS] + [means["mean_final"]]
            means["multiscale_mean"] = torch.cat([F.normalize(x, dim=-1) for x in components], dim=-1)
            for key, value in means.items():
                values[key].append(value)
    result = {key: torch.cat(items) for key, items in values.items()}
    return result if native else {key: project(value) for key, value in result.items()}


def features(model, name, texts, deadline):
    if name == "byte":
        return byte_readouts(model, texts, deadline)
    result = readouts(model, texts, DEVICE, deadline)
    result["mean_final"] = result.pop("decoded_mean")
    return {key: project(value) for key, value in result.items()}


def load_pretrained(name, directory, expected=None):
    report = json.loads((directory / "metrics.json").read_bytes())
    state = torch.load(directory / "best.pt", weights_only=True, map_location="cpu")
    identity = state["identity"]
    if identity["model"] != name or identity["manifest_sha256"] != FULL_SHA:
        raise ValueError("Mismatched 1M checkpoint")
    if state["epoch"] != report["best_pass"] or identity != report["identity"] or report["status"] != "complete":
        raise ValueError("Expected the verified best checkpoint of a completed arm")
    if expected is not None and len(report["history"]) != expected:
        raise ValueError("Training arm completed an unexpected number of passes")
    model = build_model("byte" if name == "byte" else "deep", DEVICE)
    model.load_state_dict(state["model"])
    if name == "fixed":
        policy = report["fixed_calibration"]
        for (_, layer), stride in zip(routing_modules(model), policy["strides"], strict=True):
            layer.register_forward_hook(partial(fix_boundary_selection, stride), with_kwargs=True)
    return model, dict(identity=identity, epoch=state["epoch"])


def property_probes(model, model_name, data, deadline):
    output = {}
    for dataset, benchmark in data.items():
        rows = benchmark["splits"]
        vectors = {split: features(model, model_name, [row["smiles"] for row in rows[split]], deadline)
                   for split in SPLITS}
        output[dataset] = {}
        for task in benchmark["tasks"]:
            indices = {split: [i for i, row in enumerate(rows[split]) if task in row["labels"]] for split in SPLITS}
            selected = {split: [rows[split][i] for i in indices[split]] for split in SPLITS}
            output[dataset][task] = {
                key: fit_head({split: vectors[split][key][indices[split]] for split in SPLITS},
                              selected, task, deadline) for key in COMMON
            }
    return output


def structure_probes(model, name, queries, deadline):
    if not queries:
        raise ValueError("Need structure-sensitive queries")
    texts = sorted({text for row in queries for text in (row["canonical"], row["alternate"], *row["negatives"])})
    values = features(model, name, texts, deadline)
    near_ties = [row for row in queries if max(row["negative_histogram_cosines"])
                 >= row["positive_histogram_cosine"] - .01]
    probes = {}
    for key, value in values.items():
        vectors = dict(zip(texts, value, strict=True))
        probes[key] = dict(all=score_queries(queries, vectors),
                           near_tie=score_queries(near_ties, vectors) if near_ties else None)
    return {"readouts": probes, "byte_histogram": histogram_score(queries),
            "near_tie_histogram": histogram_score(near_ties) if near_ties else None}


def evaluate(root, run_id, frozen_manifest, transfer_manifest, output, deadline, commit):
    raw = frozen_manifest.read_bytes()
    full = gzip.decompress(raw)
    transfer_raw = transfer_manifest.read_bytes()
    transfer_data = json.loads(transfer_raw)
    if sha256(raw) != FULL_SHA or transfer_data["chembl_manifest_sha256"] != sha256(full):
        raise ValueError("The transfer manifest must be decontaminated against this exact 1M split")
    test = [row["smiles"] for row in json.loads(full)["splits"]["test"]]
    hard = queries_for(test)
    pairs = transfer_data["representation_pairs"]
    report = dict(chembl_manifest_sha256=FULL_SHA, transfer_manifest_sha256=sha256(transfer_raw),
                  protocol=dict(projection_width=PROBE_WIDTH, probe_updates=PROBE_STEPS,
                                readouts=list(COMMON), structure_source="held-out ChEMBL test"), models={})
    for name in ("learned", "fixed", "byte"):
        model, identity = load_pretrained(name, root / f"{run_id}-{name}", expected=5)
        canonical = features(model, name, [row["canonical"] for row in pairs], deadline)
        alternate = features(model, name, [row["alternate"] for row in pairs], deadline)
        report["models"][name] = dict(
            checkpoint=identity,
            property_probes=property_probes(model, name, transfer_data["datasets"], deadline),
            alternate_smiles={key: serialization_metrics(canonical[key], alternate[key]) for key in canonical},
            hard_retrieval=structure_probes(model, name, hard, deadline),
        )
        write_json(output, report)
        commit()
        print(f"Frozen downstream evaluation completed for {name}", flush=True)
        del model
        torch.cuda.empty_cache()
    return {"completed": list(report["models"])}
