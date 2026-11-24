"""Bounded Phase 6B comparison from a common 1M H-Net checkpoint."""

from collections import Counter
import hashlib
import json
import math
import random
import time

import torch

from mol_reconstruction.data import write_json
from .architectures import build_model, parameter_budget
from .corpus import batches
from .downstream import assert_budget
from .million_pretraining import FULL_SHA, PASSES, load_splits
from .molecular_consistency import MODES, auxiliary_forward, make_record, sequence_readouts
from .scale import SEED
from .structure_retrieval import queries_for, score_queries
from .train import DEVICE, checkpoint, evaluate, make_optimizer, parameter_count


UPDATES = 64
MOLECULES_PER_UPDATE = 16
TRAIN_MINING_POOL = 16_384
BASE_RATE = 3e-5
WARMUP_UPDATES = 8
WEIGHTS = (.05, .05, .05, .05, .05)


def training_schedule(training, *, seed=SEED, updates=UPDATES, width=MOLECULES_PER_UPDATE,
                      pool_size=TRAIN_MINING_POOL):
    if width < 2 or updates < 1:
        raise ValueError("Require at least two molecules per update and one update")
    rng = random.Random(seed)
    pool = rng.sample(training, min(len(training), pool_size))
    record_cache = {}

    def get_record(text):
        if text not in record_cache:
            record_cache[text] = make_record(text, rng)
        return record_cache[text]

    hard_pairs = []
    paired_identities = set()
    queries = queries_for(pool)
    rng.shuffle(queries)
    for row in queries:
        anchor = row["canonical"]
        if anchor in paired_identities:
            continue
        left = get_record(anchor)
        if left is None:
            continue
        for text in row["negatives"]:
            if text in paired_identities:
                continue
            right = get_record(text)
            if right is not None:
                hard_pairs.append((anchor, left, text, right))
                paired_identities.update((anchor, text))
                break
        if len(hard_pairs) == updates:
            break
    if not hard_pairs:
        raise ValueError("Training sample has no usable same-formula distinct-connectivity pairs")

    schedule = []
    fillers = iter(text for text in pool if text not in paired_identities)
    for index in range(updates):
        _, left, _, right = hard_pairs[index % len(hard_pairs)]
        batch = [left, right]
        while len(batch) < width:
            text = next(fillers, None)
            if text is None:
                raise ValueError("Insufficient eligible training molecules for the requested schedule")
            record = get_record(text)
            if record is not None:
                batch.append(record)
        schedule.append(batch)
    return schedule, len(hard_pairs)


def serialize_schedule(schedule):
    return [[tuple(view.smiles for view in record.views) for record in update] for update in schedule]


@torch.no_grad()
def evaluate_views(model, queries, examples, device, deadline):
    model.eval()
    near_ties = [row for row in queries if max(row["negative_histogram_cosines"])
                 >= row["positive_histogram_cosine"] - .01]
    smiles = sorted({text for row in queries for text in (row["canonical"], row["alternate"], *row["negatives"])})
    representations = {}
    for texts in batches(smiles, 32):
        assert_budget(deadline)
        for readout, vectors in sequence_readouts(model, texts, device).items():
            representations.setdefault(readout, {}).update(zip(texts, vectors.cpu(), strict=True))
    report = {readout: dict(full=score_queries(queries, vectors),
                            near_tie=score_queries(near_ties, vectors) if near_ties else None)
              for readout, vectors in representations.items()}

    totals = [Counter(), Counter()]
    weighted = [Counter(), Counter()]
    for records in batches(examples, 16):
        assert_budget(deadline)
        if len(records) < 2:
            continue
        _, metrics = auxiliary_forward(model, records, device, mode="hierarchy", weights=WEIGHTS)
        for stage, (counts, soft) in enumerate(zip(totals, weighted, strict=True), 1):
            values = metrics[f"stage_{stage}"]
            counts.update({key: int(value) for key, value in values.items()
                           if isinstance(value, int) or key == "hard_pair_agreement"})
            soft.update(consistency=float(values["consistency"]) * values["eligible_atom_pairs"],
                        disconnected=float(values["disconnected_span_mass"]) * values["chunks"],
                        split_atom=float(values["split_atom_mass"]) * values["multibyte_atoms"])
    coherence = []
    for counts, soft in zip(totals, weighted, strict=True):
        pairs, chunks, atoms = counts["eligible_atom_pairs"], counts["chunks"], counts["multibyte_atoms"]
        coherence.append(dict(counts, co_membership_mse=soft["consistency"] / pairs if pairs else None,
                              soft_disconnected_span_mass=soft["disconnected"] / chunks if chunks else None,
                              soft_multibyte_split_mass=soft["split_atom"] / atoms if atoms else None))
    return {"retrieval": report, "routing_coherence": coherence}


def assess(model, validation, queries, examples, deadline):
    assert_budget(deadline)
    result = evaluate(model, validation, 128, collect=True)
    return dict(validation_bpb=result["bits_per_byte"], stages=result["stages"],
                **evaluate_views(model, queries, examples, DEVICE, deadline))


def train_step(model, optimizer, batch, device, mode, update, base_rates):
    model.train()
    scale = min(update / WARMUP_UPDATES, 1.)
    for group, rate in zip(optimizer.param_groups, base_rates, strict=True):
        group["lr"] = rate * scale
    optimizer.zero_grad(set_to_none=True)
    loss, metrics = auxiliary_forward(model, batch, device, mode=mode, weights=WEIGHTS)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    if not bool(torch.isfinite(loss) & torch.isfinite(grad_norm)):
        raise FloatingPointError(f"Nonfinite loss or gradients at {mode} update {update}")
    optimizer.step()
    return metrics | dict(objective=float(loss.detach()), grad_norm=float(grad_norm.detach()))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as file:
        digestor = hashlib.sha256()
        for piece in iter(lambda: file.read(1024 * 1024), b""):
            digestor.update(piece)
        return digestor.hexdigest()


def compare(root, run_id, manifest_dir, directory, deadline, commit):
    """Run matched original, molecular contrastive, and hierarchy-aware continuations."""
    source_path = root / "chembl36-million-01-learned" / "best.pt"
    state = torch.load(source_path, weights_only=True, map_location="cpu")
    source_metrics = json.loads(source_path.with_name("metrics.json").read_bytes())
    if (state["identity"]["manifest_sha256"] != FULL_SHA or state["identity"]["model"] != "learned"
            or source_metrics["status"] != "complete" or len(source_metrics["history"]) != PASSES
            or source_metrics["best_pass"] != state["epoch"]
            or source_metrics["identity"] != json.loads(json.dumps(state["identity"]))):
        raise ValueError("Expected the best checkpoint and matching metrics from a completed learned 1M run")
    rows = load_splits(manifest_dir)
    training, validation = rows["train"], rows["validation"]
    held_out = set(validation)
    if any(text in held_out for text in training):
        raise ValueError("Training and validation must be identity-disjoint")
    schedule, pairs = training_schedule(training)
    queries = queries_for(validation)
    # The train and validation pools never share underlying molecular identities.
    rng = random.Random(SEED)
    sample = rng.sample(validation, 112)
    examples = [record for text in sample if (record := make_record(text, rng)) is not None][:96]
    if len(examples) < 2:
        raise ValueError("Need an independent aligned validation sample")
    del rows, training

    report = dict(status="running", run_id=run_id, source_pass=state["epoch"],
                  source_sha256=file_digest(source_path), manifest_sha256=FULL_SHA,
                  settings=dict(seed=SEED, updates=UPDATES, molecules_per_update=MOLECULES_PER_UPDATE,
                                base_lr=BASE_RATE, warmup_updates=WARMUP_UPDATES, weights=list(WEIGHTS),
                                hard_negative_training_pairs=pairs, schedule_sha256=digest(serialize_schedule(schedule)),
                                validation_queries=len(queries), validation_query_sha256=digest(queries),
                                aligned_validation_molecules=len(examples)),
                  arms={})
    output = directory / "metrics.json"

    def persist():
        write_json(output, report)
        commit()

    torch.manual_seed(SEED)
    model = build_model("deep", DEVICE)
    if parameter_count(model) != parameter_budget("deep"):
        raise ValueError("Unexpected learned H-Net parameter count")
    try:
        model.load_state_dict(state["model"])
        report["before"] = assess(model, validation, queries, examples, deadline)
        persist()
        for mode in MODES:
            torch.manual_seed(SEED)
            model.load_state_dict(state["model"])
            optimizer = make_optimizer(model, 2, BASE_RATE)
            base_rates = [group["lr"] for group in optimizer.param_groups]
            arm = report["arms"][mode] = dict(status="running", history=[])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            totals = Counter()
            for update, batch in enumerate(schedule, 1):
                assert_budget(deadline)
                step = train_step(model, optimizer, batch, DEVICE, mode, update, base_rates)
                totals.update({key: float(value) for key, value in step.items() if not isinstance(value, dict)})
                for phase in ("stage_1", "stage_2"):
                    if phase in step:
                        totals.update({f"{phase}_{key}": float(value) for key, value in step[phase].items()})
                if update % 16 == 0 or update == len(schedule):
                    torch.cuda.synchronize()
                    arm["history"].append(dict(update=update, bytes=int(totals["bytes"]),
                                               train_seconds=time.perf_counter() - started,
                                               train_bpb=totals["prediction_nats"] / totals["bytes"] / math.log(2.),
                                               cumulative=dict(totals)))
                    persist()
            arm["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            del optimizer
            arm["after"] = assess(model, validation, queries, examples, deadline)
            arm.update(status="complete", bytes=int(totals["bytes"]), updates=UPDATES)
            checkpoint(directory / f"{mode}.pt", dict(model=model.state_dict(), source_pass=state["epoch"],
                                                      manifest_sha256=FULL_SHA, mode=mode, updates=UPDATES))
            persist()
            print(f"{mode}: {arm['after']['validation_bpb']:.4f} BPB, {arm['bytes']} matched data bytes", flush=True)
        if len({arm["bytes"] for arm in report["arms"].values()}) != 1:
            raise RuntimeError("Continuation arms consumed different quantities of data")
        report["status"] = "complete"
    except (TimeoutError, FloatingPointError) as error:
        report.update(status="deadline_reached" if isinstance(error, TimeoutError) else "unstable",
                      stop_reason=str(error))
    persist()
    return {"status": report["status"], "completed_arms": sum(row["status"] == "complete"
                                                             for row in report["arms"].values())}
