"""Transfer evaluation of frozen representations from each original H-Net scale."""

import json
import math
import random
from contextlib import contextmanager
from pathlib import Path

import torch
from rdkit import Chem
from torch.nn import functional as F

from mol_reconstruction.data import write_json
from .corpus import SPLITS, batches, packed
from .downstream import (ENCODE_BATCH, PROBE_STEPS, SEED, assert_budget, binary_metrics, load_model,
                         serialization_metrics, sha256)
from .train import DEVICE

PROBE_WIDTH = 128
READOUTS = ("final_byte", "decoded_mean", "byte_encoder_mean", "stage_1_mean", "stage_2_mean",
            "multiscale_mean")
GRAPH_TASKS = ("aromatic_ring_present", "two_or_more_rings", "carbonyl_present")


def pooled_mean(states, offsets):
    states = states.float()
    end = offsets[1:].long()
    start = offsets[:-1].long() + (offsets.diff() > 1)
    # Exclude BOS where genuine byte/chunk states are available. A single
    # surviving position uses that position instead of dividing by zero.
    cumulative = F.pad(states.cumsum(dim=0), (0, 0, 1, 0))
    return (cumulative[end] - cumulative[start]) / (end - start).unsqueeze(-1)


@contextmanager
def capture_levels(model, positions=None):
    root = model.backbone
    middle = root.main_network
    inner = middle.main_network
    captured = {}
    handles = []

    def save(name, tuple_output):
        def hook(_module, _args, kwargs, result):
            encoded = result[0] if tuple_output else result
            captured[name] = pooled_mean(encoded, kwargs["cu_seqlens"])
            if positions is not None:
                positions[name] = positions.get(name, 0) + encoded.shape[0]
        return hook

    try:
        handles.append(root.encoder.register_forward_hook(save("byte_encoder_mean", False), with_kwargs=True))
        handles.append(middle.register_forward_hook(save("stage_1_mean", True), with_kwargs=True))
        handles.append(inner.main_network.register_forward_hook(save("stage_2_mean", False), with_kwargs=True))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def readouts(model, records, device, deadline, *, positions=None, completed=False):
    model.eval()
    values = {name: [] for name in READOUTS}
    if completed:
        values.update(stage_1_completed=[], stage_2_completed=[])
    with capture_levels(model, positions) as levels:
        for texts in batches(records, ENCODE_BATCH):
            assert_budget(deadline)
            ids, _, offsets, longest = packed(texts, device)
            levels.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output, routes = model.backbone(model.embeddings(ids), cu_seqlens=offsets, max_seqlen=longest)
            levels["final_byte"] = output[(offsets[1:] - 1).long()].float()
            levels["decoded_mean"] = pooled_mean(output, offsets)
            components = ("byte_encoder_mean", "stage_1_mean", "stage_2_mean", "decoded_mean")
            levels["multiscale_mean"] = torch.cat([F.normalize(levels[name], dim=-1) for name in components], dim=-1)
            if completed:
                starts = torch.arange(len(ids), device=device)
                # Internal chunk starts close the preceding chunk. Drop BOS-only spans.
                first = offsets[:-1].long()
                last = offsets[1:].long() - 1
                for stage, route in enumerate(routes, 1):
                    starts = starts[route.boundary_mask]
                    record = torch.bucketize(starts, last, right=False)
                    inner = starts > first[record] + 1
                    endpoints = torch.cat((starts[inner] - 1, last))
                    owners = torch.cat((record[inner], torch.arange(len(last), device=device)))
                    pooled = output.new_zeros((len(last), output.shape[-1]), dtype=torch.float32)
                    counts = torch.bincount(owners, minlength=len(last))
                    levels[f"stage_{stage}_completed"] = pooled.index_add_(0, owners, output[endpoints].float()) / counts[:, None]
            for name, tensor in levels.items():
                values[name].append(tensor)
    return {name: torch.cat(items) for name, items in values.items()}


def project(features):
    """Fixed, seeded projection equalizes probe dimensions without using labels."""
    rng = torch.Generator().manual_seed(SEED)
    weights = torch.randn(features.shape[-1], PROBE_WIDTH, generator=rng).to(features.device)
    return F.normalize(features, dim=-1) @ weights


def score_rows(rows, scores, task):
    target = [row["labels"][task] for row in rows]
    scores = scores.detach().flatten().tolist()
    novel = [index for index, row in enumerate(rows) if not row["pretraining_scaffold_seen"]]
    return {
        "all": binary_metrics(target, scores),
        "pretraining_scaffold_unseen": binary_metrics([target[index] for index in novel],
                                                       [scores[index] for index in novel]),
    }


def fit_head(features, rows, task, deadline, initialization=None):
    device = features["train"].device
    torch.manual_seed(SEED)
    layer = torch.nn.Linear(features["train"].shape[-1], 1, device=device)
    if initialization is not None:
        with torch.no_grad():
            layer.weight.copy_(initialization[0].unsqueeze(0))
            layer.bias.fill_(initialization[1])
    target = torch.tensor([row["labels"][task] for row in rows["train"]], dtype=torch.float32, device=device)
    positives = int(target.sum())
    if positives in (0, len(target)):
        return dict(status="missing_training_class")
    weight = target.new_tensor((len(target) - positives) / positives)
    schedule = list(range(len(target)))
    rng = random.Random(SEED)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=.003)
    start = len(schedule)
    for _ in range(PROBE_STEPS):
        assert_budget(deadline)
        if start == len(schedule):
            rng.shuffle(schedule)
            start = 0
        selected = schedule[start:start + ENCODE_BATCH]
        start += len(selected)
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(layer(features["train"][selected]).flatten(),
                                                   target[selected], pos_weight=weight)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return {split: score_rows(rows[split], layer(features[split]), task)
                for split in ("validation", "test")}


def add_structure_labels(rows):
    carbonyl = Chem.MolFromSmarts("[CX3]=[OX1]")
    result = {}
    for split in SPLITS:
        result[split] = []
        for row in rows[split]:
            mol = Chem.MolFromSmiles(row["smiles"])
            rings = mol.GetRingInfo().AtomRings()
            labels = dict(
                aromatic_ring_present=int(any(all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
                                              for ring in rings)),
                two_or_more_rings=int(len(rings) >= 2),
                carbonyl_present=int(mol.HasSubstructMatch(carbonyl)),
            )
            result[split].append(row | {"labels": row["labels"] | labels})
    return result


def native_margin(model):
    positive, negative = ord("1"), ord("0")
    weights = model.lm_head.weight.detach().float()
    bias = model.lm_head.bias
    bias_delta = float(bias[positive] - bias[negative]) if bias is not None else 0.0
    return weights[positive] - weights[negative], bias_delta


def evaluate(downstream_manifest, checkpoint, output, deadline=None, commit=None):
    content = Path(downstream_manifest).read_bytes()
    data = json.loads(content)
    manifest_hash = data["chembl_manifest_sha256"]
    model, _, identity = load_model(Path(checkpoint), "learned-best", manifest_hash, DEVICE)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    initialized = native_margin(model)
    result = dict(
        checkpoint=identity, chembl_manifest_sha256=manifest_hash, downstream_manifest_sha256=sha256(content),
        readouts={
            "final_byte": "last byte of the outer decoder",
            "decoded_mean": "mean of valid outer decoder states",
            "byte_encoder_mean": "mean before first learned compaction",
            "stage_1_mean": "mean on first compressed resolution after its nested processing",
            "stage_2_mean": "mean of deepest Transformer states before width truncation and expansion",
            "multiscale_mean": "concatenated L2-normalized encoder, stage 1, stage 2, and decoded means",
        },
        protocol=dict(projection_width=PROBE_WIDTH, updates=PROBE_STEPS, seed=SEED,
                      native_head="frozen 1-minus-0 next-byte margin and equal-budget initialization comparison, "
                                  "without prompting or generation"),
        properties={}, representation_consistency={},
    )
    for dataset, value in data["datasets"].items():
        assert_budget(deadline)
        rows = add_structure_labels(value["splits"]) if dataset == "bbbp" else value["splits"]
        features = {split: readouts(model, [row["smiles"] for row in rows[split]], DEVICE, deadline)
                    for split in SPLITS}
        projected = {split: {name: project(features[split][name]) for name in READOUTS} for split in SPLITS}
        tasks = value["tasks"] + (list(GRAPH_TASKS) if dataset == "bbbp" else [])
        result["properties"][dataset] = {}
        for task in tasks:
            selected = {split: [i for i, row in enumerate(rows[split]) if task in row["labels"]]
                        for split in SPLITS}
            task_rows = {split: [rows[split][i] for i in selected[split]] for split in SPLITS}
            task_report = {}
            for name in READOUTS:
                task_features = {split: projected[split][name][selected[split]] for split in SPLITS}
                task_report[name] = fit_head(task_features, task_rows, task, deadline)
            if task in value["tasks"]:
                last = {split: features[split]["final_byte"][selected[split]] for split in SPLITS}
                task_report["native_head_transfer"] = dict(
                    zero_shot={split: score_rows(task_rows[split], last[split] @ initialized[0] + initialized[1], task)
                               for split in ("validation", "test")},
                    initialized=fit_head(last, task_rows, task, deadline, initialized),
                    random_initialized=fit_head(last, task_rows, task, deadline),
                )
            result["properties"][dataset][task] = task_report
            print(f"Hierarchical readout {dataset}/{task}: {len(READOUTS)} frozen probes", flush=True)
            write_json(output, result)
            if commit is not None:
                commit()
    pairs = data["representation_pairs"]
    canonical = readouts(model, [pair["canonical"] for pair in pairs], DEVICE, deadline)
    alternate = readouts(model, [pair["alternate"] for pair in pairs], DEVICE, deadline)
    result["representation_consistency"] = {name: serialization_metrics(project(canonical[name]),
                                                                        project(alternate[name]))
                                            for name in READOUTS}
    write_json(output, result)
    if commit is not None:
        commit()
    return result
