"""Bounded Phase 6B comparison from a common 1M H-Net checkpoint."""

from collections import Counter
from statistics import median
import hashlib
import json
import math
import random
import time

import torch

from mol_reconstruction.data import write_json
from .architectures import build_model, parameter_budget
from .boundary_audit import cuts_from_starts, lex, motif_occurrences
from .consistency_data import BATCH_SIZE, RECORDS, read_batches
from .corpus import batches, packed
from .decoder_audit import causal_error
from .deep_comparison import load_checkpoint
from .downstream import assert_budget
from .million_pretraining import FULL_SHA, PASSES, load_splits
from .million_transfer import property_probes, structure_probes
from .molecular_consistency import MODES, auxiliary_forward, make_record, objective_terms, sequence_readouts
from .scale import SEED
from .structure_retrieval import queries_for, score_queries
from .train import DEVICE, checkpoint, evaluate, forward, make_optimizer, parameter_count, routing_modules, trace


UPDATES = math.ceil(RECORDS / BATCH_SIZE)
BASE_RATE = 3e-5
WARMUP_UPDATES = 40
CHECKPOINT_INTERVAL = 196
GPU_HOURLY = 2.0613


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
        _, metrics = auxiliary_forward(model, records, device, mode="original", diagnose=True)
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
                projected_structure_retrieval=structure_probes(model, "learned", queries, deadline),
                **motif_diagnostics(model, examples),
                **evaluate_views(model, queries, examples, DEVICE, deadline))


@torch.no_grad()
def motif_diagnostics(model, records):
    totals = [{"observed": Counter(), "contained": Counter()} for _ in (1, 2)]
    examples = []
    for group in batches(records, 16):
        texts = [view.smiles for row in group for view in row.views]
        ids, _, offsets, longest = packed(texts, DEVICE)
        _, routes = forward(model, ids, offsets, longest)
        for text, stages in zip(texts, trace(texts, routes), strict=True):
            motifs = motif_occurrences(text, lex(text))
            cuts = [cuts_from_starts(points, len(text)) for points in stages]
            for points, counts in zip(cuts, totals, strict=True):
                for motif, start, end in motifs:
                    counts["observed"][motif] += 1
                    counts["contained"][motif] += not any(start < cut < end for cut in points)
            if len(examples) < 12:
                examples.append(dict(smiles=text, chunks=[
                    [text[a:b] for a, b in zip([0, *points], [*points, len(text)], strict=True)] for points in cuts]))
    return dict(motif_containment=totals, chunk_examples=examples)


def train_step(model, optimizer, batch, device, mode, update, base_rates, weight):
    model.train()
    scale = min(update / WARMUP_UPDATES, 1.)
    for group, rate in zip(optimizer.param_groups, base_rates, strict=True):
        group["lr"] = rate * scale
    optimizer.zero_grad(set_to_none=True)
    loss, metrics = auxiliary_forward(model, batch, device, mode=mode, weight=weight)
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



def gradient_norm(gradients):
    values = [gradient.float().norm() for gradient in gradients if gradient is not None]
    return float(torch.stack(values).norm()) if values else 0.0


def preflight(model, initial, sample, directory, deadline):
    torch.manual_seed(SEED)
    model.load_state_dict(initial)
    model.eval()
    with torch.no_grad():
        causal = causal_error(model, "CC(=O)O", "CC(=N)N")
    if not all(value for key, value in causal.items() if key.endswith("within_tolerance")):
        raise RuntimeError("Causal prefix or packed-neighbor check failed")
    report = dict(causality=causal, arms={})
    params = tuple(model.parameters())
    indices = {id(parameter): i for i, parameter in enumerate(params)}
    routers = [[indices[id(parameter)] for parameter in module.parameters()]
               for _, module in routing_modules(model)]
    embedding = indices[id(model.embeddings.weight)]
    head = indices[id(model.lm_head.weight)]
    smoke_path = directory / "preflight-reload.pt"
    for mode in MODES:
        assert_budget(deadline)
        torch.manual_seed(SEED)
        model.load_state_dict(initial)
        model.train()
        optimizer = make_optimizer(model, 2, BASE_RATE)
        base_rates = [group["lr"] for group in optimizer.param_groups]
        original, auxiliary, diagnostics = objective_terms(model, sample, DEVICE, mode=mode, diagnose=True)
        grad_original = torch.autograd.grad(original, params, retain_graph=mode != "original", allow_unused=True)
        original_norm = gradient_norm(grad_original)
        del grad_original
        if not math.isfinite(original_norm) or original_norm <= 0 or not bool(torch.isfinite(original)):
            raise RuntimeError(f"Nonfinite or zero original-objective gradient in {mode}")
        weight = 0.
        aux_norm = 0.
        intended = []
        if mode != "original":
            grad_aux = torch.autograd.grad(auxiliary, params, allow_unused=True)
            intended = ([gradient_norm([grad_aux[embedding]])] if mode == "contrastive" else
                        [gradient_norm([grad_aux[i] for i in indices_at_stage]) for indices_at_stage in routers])
            aux_norm = gradient_norm(grad_aux)
            if (not bool(torch.isfinite(auxiliary)) or not math.isfinite(aux_norm) or aux_norm <= 0
                    or any(not math.isfinite(value) or value <= 0 for value in intended)
                    or grad_aux[head] is not None):
                raise RuntimeError(f"Auxiliary gradient check failed for {mode}")
            weight = min(.05, .20 * original_norm / aux_norm)
            del grad_aux
        counts = [diagnostics[f"stage_{stage}"] for stage in (1, 2)]
        compression = [row["input_positions"] / row["output_positions"] for row in counts]
        if any(not .55 * target <= observed <= 1.65 * target
               for observed, target in zip(compression, (2, 3), strict=True)):
            raise RuntimeError(f"Collapsed compression during preflight for {mode}: {compression}")
        times = []
        torch.cuda.reset_peak_memory_stats()
        snapshot = model.embeddings.weight.detach().clone()
        for update in range(1, 5):
            torch.cuda.synchronize()
            start = time.perf_counter()
            train_step(model, optimizer, sample, DEVICE, mode, update, base_rates, weight)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        if torch.equal(snapshot, model.embeddings.weight):
            raise RuntimeError(f"No optimizer update in {mode}")
        report["arms"][mode] = dict(original_grad_norm=original_norm, auxiliary_grad_norm=aux_norm,
                                    intended_grad_norms=intended, weight=weight, compression=compression,
                                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                    repeated_batch_seconds=times, warm_step_seconds=median(times[1:]))
        if mode == "original":
            checkpoint(smoke_path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), update=4))
            restored = load_checkpoint(smoke_path)
            if restored["update"] != 4 or {int(entry["step"]) for entry in restored["optimizer"]["state"].values()} != {4}:
                raise RuntimeError("Checkpoint update count did not round-trip")
            train_step(model, optimizer, sample, DEVICE, mode, 5, base_rates, weight)
            expected = model.embeddings.weight.detach().clone()
            model.load_state_dict(restored["model"])
            optimizer = make_optimizer(model, 2, BASE_RATE)
            optimizer.load_state_dict(restored["optimizer"])
            train_step(model, optimizer, sample, DEVICE, mode, 5, base_rates, weight)
            if not torch.allclose(expected, model.embeddings.weight, atol=2e-6, rtol=2e-5):
                raise RuntimeError("Reloaded optimizer changed the next update")
            report["checkpoint_continuation"] = "passed"
            smoke_path.unlink()
    report["estimated_training_seconds"] = sum(row["warm_step_seconds"] for row in report["arms"].values()) * UPDATES
    report["estimated_training_cost"] = report["estimated_training_seconds"] * GPU_HOURLY / 3600
    return report


def compare(root, run_id, manifest_dir, directory, deadline, commit):
    """Run one pass per independent objective, with a fail-closed GPU preflight."""
    source_path = root / "chembl36-million-01-learned" / "best.pt"
    state = torch.load(source_path, weights_only=True, map_location="cpu")
    source_metrics = json.loads(source_path.with_name("metrics.json").read_bytes())
    if (state["identity"]["manifest_sha256"] != FULL_SHA or state["identity"]["model"] != "learned"
            or source_metrics["status"] != "complete" or len(source_metrics["history"]) != PASSES
            or source_metrics["best_pass"] != state["epoch"] or source_metrics["identity"] != state["identity"]):
        raise ValueError("Expected the matching best checkpoint of a completed 1M learned arm")
    if not (root / "chembl36-million-transfer-01" / "transfer.json").exists():
        raise ValueError("Run the frozen baseline evaluation first")
    baseline = json.loads((root / "chembl36-million-transfer-01" / "transfer.json").read_bytes())
    if set(baseline["models"]) != {"learned", "fixed", "byte"}:
        raise ValueError("The three frozen baseline evaluations must all complete")
    schedule = root / "chembl36-consistency-100k-v1.jsonl.gz"
    schedule_sha = file_digest(schedule)
    transfer_data = json.loads((root / "chembl36-million-transfer-v1.json").read_bytes())
    if file_digest(root / "chembl36-million-transfer-v1.json") != baseline["transfer_manifest_sha256"]:
        raise ValueError("Continuation probes must use the verified baseline splits")
    validation = load_splits(manifest_dir)["validation"]
    queries = queries_for(validation)
    rng = random.Random(SEED)
    examples = [record for text in rng.sample(validation, 112) if (record := make_record(text, rng)) is not None][:96]
    if len(examples) < 2 or not queries:
        raise ValueError("Insufficient independent held-out data")
    report = dict(status="preflight", run_id=run_id, source_pass=state["epoch"], source_sha256=file_digest(source_path),
                  manifest_sha256=FULL_SHA, schedule_sha256=schedule_sha,
                  settings=dict(seed=SEED, updates=UPDATES, molecules=RECORDS, molecules_per_update=BATCH_SIZE,
                                base_lr=BASE_RATE, warmup_updates=WARMUP_UPDATES,
                                validation_queries=len(queries), validation_query_sha256=digest(queries),
                                aligned_validation_molecules=len(examples)), arms={})
    output = directory / "metrics.json"
    if output.is_file():
        old = json.loads(output.read_bytes())
        if (old["source_sha256"], old["schedule_sha256"], old["settings"]) != (
                report["source_sha256"], report["schedule_sha256"], report["settings"]):
            raise ValueError("Saved continuation configuration does not match")
        if old["status"] == "complete":
            return {"status": "complete", "completed_arms": len(MODES)}
        if old["status"] == "preflight_failed":
            raise RuntimeError("The previous preflight failed correctness checks")
        report = old

    def persist():
        write_json(output, report)
        commit()

    model = build_model("deep", DEVICE)
    if parameter_count(model) != parameter_budget("deep"):
        raise ValueError("Unexpected learned H-Net parameter count")
    if "preflight" not in report:
        try:
            report["preflight"] = preflight(model, state["model"], next(read_batches(schedule)), directory, deadline)
        except (RuntimeError, FloatingPointError, ValueError) as error:
            report.update(status="preflight_failed", stop_reason=str(error))
            persist()
            return {"status": report["status"], "reason": str(error)}
        persist()
        if report["preflight"]["estimated_training_seconds"] * 1.5 + 420 > deadline - time.monotonic():
            report.update(status="budget_rejected", stop_reason="Preflight estimate plus overhead exceeded runtime cap")
            persist()
            return {"status": report["status"], "estimate": report["preflight"]["estimated_training_seconds"]}
    if report["status"] == "budget_rejected":
        return {"status": report["status"]}
    report["status"] = "running"
    try:
        if "before" not in report:
            model.load_state_dict(state["model"])
            report["before"] = assess(model, validation, queries, examples, deadline)
            persist()
        for mode in MODES:
            arm = report["arms"].setdefault(mode, dict(status="running", history=[]))
            if arm["status"] == "complete":
                continue
            torch.manual_seed(SEED)
            model.load_state_dict(state["model"])
            optimizer = make_optimizer(model, 2, BASE_RATE)
            base_rates = [group["lr"] for group in optimizer.param_groups]
            weight = report["preflight"]["arms"][mode]["weight"]
            path = directory / f"{mode}-resume.pt"
            prior_seconds = skip = 0
            totals = Counter()
            if path.is_file():
                old = load_checkpoint(path)
                if old["mode"] != mode or old["schedule_sha256"] != schedule_sha:
                    raise ValueError("Saved arm state does not match the continuation schedule")
                model.load_state_dict(old["model"])
                optimizer.load_state_dict(old["optimizer"])
                arm.update(old["arm"])
                skip = old["update"]
                previous = arm["history"][-1]
                prior_seconds = previous["train_seconds"]
                totals.update(previous["cumulative"])
            arm["status"] = "running"
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            for update, batch in enumerate(read_batches(schedule, skip=skip), skip + 1):
                assert_budget(deadline)
                step = train_step(model, optimizer, batch, DEVICE, mode, update, base_rates, weight)
                totals.update({key: float(value) for key, value in step.items() if not isinstance(value, dict)})
                if update % CHECKPOINT_INTERVAL == 0 or update == UPDATES:
                    torch.cuda.synchronize()
                    seconds = prior_seconds + time.perf_counter() - started
                    arm["history"].append(dict(update=update, bytes=int(totals["bytes"]), train_seconds=seconds,
                                               train_bpb=totals["prediction_nats"] / totals["bytes"] / math.log(2.),
                                               cumulative=dict(totals)))
                    arm["peak_allocated_bytes"] = max(arm.get("peak_allocated_bytes", 0), torch.cuda.max_memory_allocated())
                    checkpoint(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), mode=mode,
                                          update=update, schedule_sha256=schedule_sha, arm=arm))
                    persist()
                    prior_seconds, started = seconds, time.perf_counter()
            del optimizer
            arm["after"] = assess(model, validation, queries, examples, deadline)
            arm["property_probes"] = property_probes(model, "learned", transfer_data["datasets"], deadline)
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
