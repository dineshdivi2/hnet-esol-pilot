"""Audit original H-Net next-byte decoding with a frozen 100K checkpoint."""

import json
import math
import random
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn import functional as F

from mol_reconstruction.data import write_json
from .boundary_audit import TOKEN
from .corpus import BOS, batches, packed
from .downstream import assert_budget, load_model, sha256
from .train import DEVICE, forward

SEED = 17
NATIVE_COUNT = 48
ABLATION_COUNT = 256
BATCH_SIZE = 16


def per_sequence(logits, offsets):
    offsets = offsets.tolist()
    return list(logits.split([b - a for a, b in zip(offsets, offsets[1:])]))


def token_categories(smiles):
    kinds = ["other"] * len(smiles)
    for match in TOKEN.finditer(smiles):
        kinds[match.start():match.end()] = [match.lastgroup] * (match.end() - match.start())
    return kinds + ["eos"]


class ByteMetrics:
    def __init__(self):
        self.nats = defaultdict(float)
        self.correct = defaultdict(int)
        self.count = defaultdict(int)

    def add(self, losses, correct, categories):
        for loss, hit, category in zip(losses.tolist(), correct.tolist(), categories, strict=True):
            self.nats[category] += loss
            self.correct[category] += hit
            self.count[category] += 1

    def result(self):
        nats = sum(value for key, value in self.nats.items() if key != "eos")
        correct = sum(value for key, value in self.correct.items() if key != "eos")
        positions = sum(value for key, value in self.count.items() if key != "eos")
        return dict(byte_positions=positions, bits_per_byte=nats / positions / math.log(2),
                    byte_accuracy=correct / positions,
                    by_target_category={
                        key: dict(positions=n, bits_per_position=self.nats[key] / n / math.log(2),
                                  accuracy=self.correct[key] / n)
                        for key, n in sorted(self.count.items())
                    })


def scores(logits, labels):
    return F.cross_entropy(logits.float(), labels, reduction="none"), logits.argmax(dim=-1) == labels


def native_logits(model, records, device, mode):
    packed_records = [packed([text], device) for text in records]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if mode == "native_singleton":
            return [model(ids.unsqueeze(0)).logits[0] for ids, *_ in packed_records]
        lengths = [record[0].numel() for record in packed_records]
        ids = torch.full((len(records), max(lengths)), BOS, dtype=torch.long, device=device)
        for row, value in enumerate(packed_records):
            ids[row, :lengths[row]] = value[0]
        mask = torch.arange(ids.shape[1], device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
        logits = model(ids, mask=mask).logits
        return [logits[row, :length] for row, length in enumerate(lengths)]


@torch.no_grad()
def path_comparison(model, texts, deadline):
    results = {}
    for mode in ("native_singleton", "native_right_padded"):
        native, packed_reference = ByteMetrics(), ByteMetrics()
        logit_deltas, nll_deltas = [], []
        argmax_matches = raw_positions = 0
        try:
            for records in batches(texts, BATCH_SIZE):
                assert_budget(deadline)
                ids, labels, offsets, longest = packed(records, DEVICE)
                logits, _ = forward(model, ids, offsets, longest)
                candidates = native_logits(model, records, DEVICE, mode)
                for text, target, reference, candidate in zip(
                        records, per_sequence(labels, offsets), per_sequence(logits, offsets), candidates, strict=True):
                    reference_loss, reference_hit = scores(reference, target)
                    candidate_loss, candidate_hit = scores(candidate, target)
                    kinds = token_categories(text)
                    packed_reference.add(reference_loss, reference_hit, kinds)
                    native.add(candidate_loss, candidate_hit, kinds)
                    # After BOS the model predicts the first byte. The last position
                    # predicts EOS, which is reported separately from raw-byte BPB.
                    valid = target < 256
                    logit_deltas.append((candidate[valid].float() - reference[valid].float()).abs().flatten().cpu())
                    nll_deltas.append((candidate_loss[valid] - reference_loss[valid]).abs().cpu() / math.log(2))
                    argmax_matches += int((candidate[valid].argmax(-1) == reference[valid].argmax(-1)).sum())
                    raw_positions += len(text)
        except (AssertionError, NotImplementedError, RuntimeError, ValueError) as error:
            if "illegal memory access" in str(error).lower():
                raise
            results[mode] = dict(status="failed", error=f"{type(error).__name__}: {error}")
            continue
        logit_gap = torch.cat(logit_deltas)
        nll_gap = torch.cat(nll_deltas)
        results[mode] = dict(
            status="complete", molecules=len(texts), candidate=native.result(), reference=packed_reference.result(),
            delta_bpb=native.result()["bits_per_byte"] - packed_reference.result()["bits_per_byte"],
            argmax_agreement=argmax_matches / raw_positions, absolute_logit_delta_mean=float(logit_gap.mean()),
            absolute_logit_delta_max=float(logit_gap.max()), absolute_byte_nll_delta_p95=float(nll_gap.quantile(.95)),
        )
    return results


@contextmanager
def zero_dechunk(model, stage):
    """Zero only the dechunker's activation. Original residual and decoder paths stay put."""
    if stage is None:
        yield
        return
    if stage not in (1, 2):
        raise ValueError("Expected dechunking stage 1 or 2")
    unit = model.backbone if stage == 1 else model.backbone.main_network
    handle = unit.dechunk_layer.register_forward_hook(lambda _mod, _args, result: torch.zeros_like(result))
    try:
        yield
    finally:
        handle.remove()


def causal_error(model, text, suffix_change):
    pair = [text, "CCO"]
    changed = [suffix_change, "CCO"]
    if len(text) != len(suffix_change) or text == suffix_change:
        raise ValueError("Need distinct same-length strings for the causal suffix test")
    seen = 1  # BOS plus the shared raw-byte prefix.
    for left, right in zip(text, suffix_change, strict=True):
        if left != right:
            break
        seen += 1
    a = packed(pair, DEVICE)
    b = packed(changed, DEVICE)
    first, _ = forward(model, a[0], a[2], a[3])
    second, _ = forward(model, b[0], b[2], b[3])
    prefix, changed_prefix = first[:seen].float(), second[:seen].float()
    neighbor, changed_neighbor = first[len(text) + 1:].float(), second[len(text) + 1:].float()
    return dict(
        suffix_prefix_max_absolute=float((prefix - changed_prefix).abs().max()),
        packed_neighbor_max_absolute=float((neighbor - changed_neighbor).abs().max()),
        suffix_prefix_within_tolerance=bool(torch.allclose(prefix, changed_prefix, atol=.04, rtol=.04)),
        packed_neighbor_within_tolerance=bool(torch.allclose(neighbor, changed_neighbor, atol=.04, rtol=.04)),
    )


@torch.no_grad()
def ablation_metrics(model, texts, stage, deadline):
    counter = ByteMetrics()
    with zero_dechunk(model, stage):
        causal = causal_error(model, "CC(=O)O", "CC(=N)N")
        for records in batches(texts, BATCH_SIZE):
            assert_budget(deadline)
            ids, labels, offsets, longest = packed(records, DEVICE)
            logits, _ = forward(model, ids, offsets, longest)
            categories = [kind for text in records for kind in token_categories(text)]
            losses, correct = scores(logits, labels)
            counter.add(losses, correct, categories)
    return counter.result() | {"causal_check": causal}


def audit(chembl_manifest, checkpoint, output, deadline=None, commit=None):
    content = Path(chembl_manifest).read_bytes()
    manifest_hash = sha256(content)
    records = [row["smiles"] for row in json.loads(content)["splits"]["validation"]]
    chosen = random.Random(SEED).sample(records, min(ABLATION_COUNT, len(records)))
    model, _, identity = load_model(Path(checkpoint), "learned-best", manifest_hash, DEVICE)
    model.eval()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "checkpoint": identity, "chembl_manifest_sha256": manifest_hash, "seed": SEED,
        "sample_split": "chembl_validation", "ablation_molecules": len(chosen),
        "interpretation": {
            "stage_1_zero": "zeros the outer dechunk contribution and removes both stages' path to final bytes",
            "stage_2_zero": "zeros the inner dechunk contribution while preserving the first stage residual path",
            "scope": "frozen checkpoint sensitivity, not a retrained architecture comparison",
        },
        "forward_paths": path_comparison(model, chosen[:NATIVE_COUNT], deadline), "ablations": {},
    }
    for key, stage in (("intact", None), ("stage_1_zero", 1), ("stage_2_zero", 2)):
        entry = ablation_metrics(model, chosen, stage, deadline)
        if stage:
            entry["delta_bpb_vs_intact"] = entry["bits_per_byte"] - result["ablations"]["intact"]["bits_per_byte"]
        result["ablations"][key] = entry
        write_json(output, result)
        if commit is not None:
            commit()
        print(f"Decoder audit {key}: {entry['bits_per_byte']:.4f} BPB", flush=True)
    return result
