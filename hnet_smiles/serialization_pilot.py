"""Independent learned, fixed, and byte baselines under two SMILES data regimes."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from rdkit import rdBase

from .bond_audit import profile
from .boundary_audit import lex
from .routing_experiment import alternate_smiles
from .routing_policies import selector
from .tpu_model import EOS, PAD, forward, initialize
from .tpu_train import encode, load_checkpoint, save_checkpoint
from mol_reconstruction.data import write_json

POLICIES = ("learned", "fixed", "byte")
REGIMES = ("canonical", "augmented")
RATIOS = (2, 3)
STRATA = ("aromatic_atom", "ring_label", "carbonyl", "carboxyl", "nitrile", "trifluoromethyl")
AROMATIC = re.compile(r"(?:\[\d*)?(?:[bcnops]|se|as)")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))["splits"]
    for key in ("smiles", "group"):
        sets = [{row[key] for row in rows} for rows in manifest.values()]
        if any(left & right for i, left in enumerate(sets) for right in sets[i + 1:]):
            raise ValueError(f"Cross-split overlap in {key}")
    return {split: [row["smiles"] for row in rows] for split, rows in manifest.items()}


def schedule(texts, seed, epoch, regime):
    rng = np.random.default_rng([seed, epoch, 887])
    values = [texts[i] for i in rng.permutation(len(texts))]
    if regime == "augmented":
        # Exactly one representation per exposure, with half selected for augmentation.
        chosen = rng.choice(len(values), size=len(values)//2, replace=False)
        alternate, changed = alternate_smiles([values[i] for i in chosen], 100000 * seed + 10000 * epoch)
        for i, text in zip(chosen, alternate):
            values[i] = text
        return values, changed
    return values, 0


def tensor_batches(texts, size, masks=False):
    for start in range(0, len(texts), size):
        batch = texts[start:start + size]
        length = 64 * math.ceil((1 + max(map(len, batch))) / 64)
        inputs, labels = encode(batch, size, length)
        strata = None
        if masks:
            strata = np.zeros((size, len(STRATA), length), dtype=bool)
            for i, text in enumerate(batch):
                for a, b, kind in lex(text):
                    if kind == "ring":
                        strata[i, 1, a:b] = True
                    if kind == "atom" and AROMATIC.match(text[a:b]):
                        strata[i, 0, a:b] = True
                molecule = profile(text)
                for name, atoms in molecule.motifs:
                    if name in STRATA:
                        for atom in atoms:
                            a, b = molecule.atoms[atom]
                            strata[i, STRATA.index(name), a:b] = True
        yield inputs, labels, strata


def predict(params, inputs, policy, rates):
    if policy == "fixed":
        dummy = jnp.zeros_like(inputs)
        first, second = (selector("fixed", dummy, dummy, p) for p in rates)
        return forward(params, inputs, RATIOS, False, second, stage_one_selection=first)
    return forward(params, inputs, RATIOS if policy == "learned" else (), policy == "learned")


def build_steps(policy, optimizer):
    @jax.jit
    def train(state, inputs, targets, rates):
        params, opt = state

        def objective(weights):
            logits, penalty, _, _ = predict(weights, inputs, policy, rates)
            losses = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
            valid = inputs != PAD
            return (losses * valid).sum() / valid.sum() + 2 * penalty

        gradient = jax.grad(objective)(params)
        updates, opt = optimizer.update(gradient, opt, params)
        return optax.apply_updates(params, updates), opt

    @jax.jit
    def evaluate(params, inputs, targets, rates):
        logits, _, offsets, overflow = predict(params, inputs, policy, rates)
        bits = optax.softmax_cross_entropy_with_integer_labels(logits, targets) / math.log(2)
        return jnp.where((inputs != PAD) & (targets != EOS), bits, 0), offsets, overflow

    @jax.jit
    def inference(params, inputs, rates):
        return predict(params, inputs, policy, rates)[0]

    return train, evaluate, inference


def score(function, params, batches, rates):
    totals = np.zeros(len(STRATA) + 1)
    counts = np.zeros(len(STRATA) + 1, dtype=int)
    groups = Counter()
    capacities = {}
    molecules = 0
    overflow = 0
    for inputs, labels, strata in batches:
        bits, offsets, excess = jax.device_get(function(params, inputs, labels, rates))
        valid = inputs != PAD
        molecules += int(valid[:, 0].sum())
        totals[0] += float(bits.sum())
        counts[0] += int((valid & (labels != EOS)).sum())
        totals[1:] += (bits[:, None, :] * strata).sum((0, 2))
        counts[1:] += strata.sum((0, 2))
        groups["bytes_and_bos"] += int(valid.sum())
        for index, stage in enumerate(offsets, start=1):
            groups[f"stage_{index}"] += int((stage >= 0).sum())
        capacities[str(inputs.shape[1])] = [inputs.shape[1], *[s.shape[1] for s in offsets]]
        overflow += sum(int(i) for i in excess)
    return dict(bpb=float(totals[0]/counts[0]), bytes=int(counts[0]), molecules=molecules,
                mean_groups={key: value/molecules for key, value in groups.items()},
                group_totals=dict(groups), padded_shapes=capacities, overflow=overflow,
                strata={key: dict(bytes=int(n), bpb=float(b/n) if n else None)
                        for key, b, n in zip(STRATA, totals[1:], counts[1:])})


def calibrate_fixed(params, batches):
    """Measure learned group totals on training representations and match a prefix clock."""
    @jax.jit
    def lengths(inputs):
        _, _, offsets, _ = predict(params, inputs, "learned", None)
        return jnp.stack([(inputs != PAD).sum(1), *[(o >= 0).sum(1) for o in offsets]], axis=1)

    observed = []
    padded = []
    for inputs, _, _ in batches:
        observed.extend(np.asarray(lengths(inputs)))
        padded.extend([inputs.shape[1]] * len(inputs))
    observed, padded = np.asarray(observed), np.asarray(padded)
    valid = observed[:, 0] > 0
    observed, padded = observed[valid], padded[valid]
    current = observed[:, 0]
    rates, totals = [], []
    for stage, ratio in enumerate(RATIOS, start=1):
        padded = np.minimum(padded, (3 * padded + 2 * ratio - 1) // (2 * ratio))
        target = int(observed[:, stage].sum())
        lower, upper = 0, 10000
        best = (math.inf, 0, 0)
        while lower <= upper:
            trial = (lower + upper) // 2
            output = np.minimum(1 + (current - 1) * trial // 10000, padded)
            total = int(output.sum())
            best = min(best, (abs(total-target), trial, total))
            if total < target:
                lower = trial + 1
            else:
                upper = trial - 1
        rate = best[1]
        rates.append(rate / 10000)
        totals.append(dict(learned=target, fixed=best[2]))
        current = np.minimum(1 + (current - 1) * rate // 10000, padded)
    return rates, totals


def prefix_check(params, policy, rates):
    left, _, _ = next(tensor_batches(["CC(=O)O", "CC(=S)N"], 2))
    logits, _, groups, _ = predict(params, left, policy, rates)
    # BOS and CC(= are common. Both logits and boundary offsets must agree.
    np.testing.assert_allclose(logits[0, :5], logits[1, :5], atol=2e-5)
    for stage in groups:
        a, b = np.asarray(stage)
        np.testing.assert_array_equal(a[(a >= 0) & (a < 5)], b[(b >= 0) & (b < 5)])


def warm_latency(function, params, batches, rates):
    selected = np.linspace(0, len(batches)-1, min(6, len(batches)), dtype=int)
    inputs = [jax.device_put(batches[i][0]) for i in selected]
    values = []
    for _ in range(4):
        start = time.perf_counter()
        for batch in inputs:
            jax.block_until_ready(function(params, batch, rates))
        values.append((time.perf_counter()-start)/len(inputs))
    return statistics.median(values[1:])


def memory_plan(train, state, inputs, targets, rates):
    # XLA's per-executable plan is available on CPU and on some accelerator backends.
    compiled = train.lower(state, inputs, targets, rates).compile()
    stats = compiled.memory_analysis()
    if stats is None:
        return None
    return {key: int(getattr(stats, key, 0) or 0) for key in (
        "argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes",
        "alias_size_in_bytes")}


def run_model(args, policy, regime, seed, epochs, validation, rates, corpus, steps):
    name = f"{regime}-{seed}-{policy}"
    output = args.output / f"{name}.json"
    checkpoint = args.output / f"{name}.npz"
    spec = dict(version=1, corpus=corpus, policy=policy, regime=regime, seed=seed,
                width=args.width, batch_size=args.batch_size, train_limit=args.train_limit,
                learning_rate=args.lr, rates=list(rates), jax=jax.__version__,
                device=str(jax.devices()[0]), rdkit=rdBase.rdkitVersion)
    if output.exists():
        cached = json.loads(output.read_text(encoding="utf-8"))
        if cached["config"] != spec:
            raise ValueError(f"Output configuration changed: {output}")
        if len(cached["history"]) == len(epochs):
            if not checkpoint.exists():
                raise ValueError(f"Missing completed checkpoint: {checkpoint}")
            return cached
    optimizer = optax.adamw(args.lr)
    params = initialize(seed, args.width, 2 if policy != "byte" else 0, policy == "learned")
    state = (params, optimizer.init(params))
    history = []
    if checkpoint.exists():
        state, history = load_checkpoint(checkpoint, state, spec)
        print(name, "resumed after epoch", len(history), flush=True)
    rates = jnp.asarray(rates, dtype=jnp.float32)
    train, evaluation, infer = steps[policy]
    prefix_check(state[0], policy, rates)
    final = None
    for epoch in range(len(history), len(epochs)):
        batches, metadata = epochs[epoch]
        started = time.perf_counter()
        for inputs, targets, _ in batches:
            state = train(state, inputs, targets, rates)
        jax.block_until_ready(state)
        elapsed = time.perf_counter() - started
        final = {key: score(evaluation, state[0], rows, rates) for key, rows in validation.items()}
        history.append(dict(epoch=epoch + 1, training_seconds=elapsed, **metadata,
                            canonical_bpb=final["canonical"]["bpb"], alternate_bpb=final["alternate"]["bpb"]))
        save_checkpoint(checkpoint, state, dict(signature=spec, history=history))
        print(name, f"epoch {epoch+1}: {final['canonical']['bpb']:.4f} / {final['alternate']['bpb']:.4f}", flush=True)
    if final is None:
        final = {key: score(evaluation, state[0], rows, rates) for key, rows in validation.items()}
    largest = max((batch for batches, _ in epochs for batch in batches),
                  key=lambda batch: batch[0].shape[1])
    device_stats = jax.devices()[0].memory_stats() or {}
    report = dict(config=spec, history=history, validation=final, causal_prefix_check=True,
                  parameters=sum(p.size for p in jax.tree.leaves(state[0])),
                  latency_seconds_per_batch=warm_latency(infer, state[0], validation["canonical"], rates),
                  max_training_shape=list(largest[0].shape),
                  xla_training_memory_plan=memory_plan(train, state, *largest[:2], rates),
                  process_device_peak_bytes=device_stats.get("peak_bytes_in_use"))
    if policy == "learned":
        report["fixed_calibration"] = calibrate_fixed(state[0], epochs[-1][0])
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=768, help="Zero uses all training molecules.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 31, 53))
    parser.add_argument("--regimes", nargs="+", choices=REGIMES, default=REGIMES)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.width) < 1 or args.width % 4 or args.train_limit < 0:
        parser.error("Invalid training dimensions.")
    if min(args.seeds) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct positive seeds.")
    splits = load_manifest(args.manifest)
    train = splits["train"]
    if args.train_limit:
        subset = np.random.default_rng(738).permutation(len(train))[:args.train_limit]
        train = [train[i] for i in subset]
    valid = splits["validation"]
    alternate, changed = alternate_smiles(valid, 761)
    validation = {key: list(tensor_batches(sorted(rows, key=len), args.batch_size, masks=True))
                  for key, rows in (("canonical", valid), ("alternate", alternate))}
    args.output.mkdir(parents=True, exist_ok=True)
    steps = {policy: build_steps(policy, optax.adamw(args.lr)) for policy in POLICIES}
    configuration = dict(corpus=digest(splits), train_identities=digest(train),
                         alternate_validation_sha256=digest(alternate), validation_molecules=len(valid),
                         train_molecules=len(train), alternate_changed=changed,
                         test_molecules=len(splits["test"]))
    reports = {"data": configuration, "runs": {}}
    for regime in args.regimes:
        for seed in args.seeds:
            epochs = []
            for epoch in range(1, args.epochs + 1):
                strings, randomized = schedule(train, seed, epoch, regime)
                metadata = dict(raw_bytes=sum(len(s.encode("utf-8")) for s in strings),
                                schedule_sha256=digest(strings), changed_strings=randomized)
                epochs.append((list(tensor_batches(strings, args.batch_size)), metadata))
            rates = [1/2, 1/3]
            for policy in POLICIES:
                report = run_model(args, policy, regime, seed, epochs, validation, rates,
                                   configuration["corpus"], steps)
                if policy == "learned":
                    rates = report["fixed_calibration"][0]
                reports["runs"][f"{regime}-{seed}-{policy}"] = report
                write_json(args.output / "pilot-results.json", reports)


if __name__ == "__main__":
    main()
