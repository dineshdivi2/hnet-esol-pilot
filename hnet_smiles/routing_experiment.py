"""Test the contribution of stage-two SMILES routing at comparable compression."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from rdkit import Chem

from .boundary_audit import MOTIFS, lex, motif_occurrences
from .routing_policies import POLICIES, prefix_atom_cuts, selector, validate_atom_cuts
from .tpu_model import EOS, PAD, forward, initialize
from .tpu_train import encode, load_checkpoint, save_checkpoint
from mol_reconstruction.data import write_json

RATIOS = (2, 3)


def prepare(texts, length, batch_size):
    size = batch_size * math.ceil(len(texts) / batch_size)
    inputs, labels = encode(texts, size, length)
    internal = np.zeros_like(inputs, dtype=bool)
    motifs = np.zeros((size, len(MOTIFS), 2, length), dtype=bool)
    for i, text in enumerate(texts):
        mask = prefix_atom_cuts(text)
        validate_atom_cuts(text, mask)
        internal[i, :len(mask)] = mask
        for motif, start, end in motif_occurrences(text, lex(text)):
            index = MOTIFS.index(motif)
            motifs[i, index, 0, start:end] = True
            motifs[i, index, 1, max(0, start-2):min(len(text), end+2)] = True
    motifs[:, :, 1] &= ~motifs[:, :, 0]
    return inputs, labels, internal, motifs


def alternate_smiles(texts, seed):
    result = []
    changed = 0
    for i, text in enumerate(texts):
        molecule = Chem.MolFromSmiles(text)
        alternates = Chem.MolToRandomSmilesVect(molecule, 5, randomSeed=seed+i,
                                                isomericSmiles=True)
        other = next((s for s in alternates if s != text), text)
        restored = Chem.MolFromSmiles(other)
        if restored is None or Chem.MolToSmiles(restored, isomericSmiles=True) != text:
            raise ValueError(f"Alternate serialization changed the molecule: {text}")
        changed += other != text
        result.append(other)
    return result, changed


def prediction(params, inputs, targets, internal, noise, parameter, name, offline=False):
    rule = None if offline and name == "learned" else selector(name, internal, noise, parameter, offline)
    logits, penalty, starts, overflow = forward(params, inputs, RATIOS, True, rule)
    losses = -jnp.take_along_axis(jax.nn.log_softmax(logits), targets[..., None], axis=-1)[..., 0]
    valid = inputs != PAD
    raw = valid & (targets != EOS)
    return jnp.where(raw, losses / math.log(2), 0), (losses * valid).sum() / valid.sum(), penalty, starts, overflow


def make_eval(name, offline=False):
    @jax.jit
    def evaluate(params, inputs, labels, internal, noise, parameter):
        bits, _, _, starts, overflow = prediction(
            params, inputs, labels, internal, noise, parameter, name, offline
        )
        return bits, starts, overflow
    return evaluate


def evaluate(params, function, data, noise, parameter, batch_size):
    inputs, labels, inside, masks = data
    sums, sizes, groups, overflow = [], [], [], 0
    motif_bits = np.zeros((len(MOTIFS), 2))
    motif_sizes = motif_bits.copy()
    internal_cuts = [0, 0]
    for start in range(0, len(inputs), batch_size):
        sl = slice(start, start+batch_size)
        bits, states, over = jax.device_get(function(
            params, inputs[sl], labels[sl], inside[sl], noise[sl], np.float32(parameter)
        ))
        overflow += int(sum(over))
        counts = np.stack([(state >= 0).sum(1) for state in states], axis=-1)
        for i, state in enumerate(states):
            internal_cuts[i] += int(np.take_along_axis(inside[sl], np.maximum(state, 0), axis=1).sum())
        groups.extend(counts.tolist())
        sums.extend(bits.sum(1).tolist())
        sizes.extend(((inputs[sl] != PAD) & (labels[sl] != EOS)).sum(1).tolist())
        motif_bits += (bits[:, None, None, :] * masks[sl]).sum((0, 3))
        motif_sizes += masks[sl].sum((0, 3))
    bits = np.asarray(sums)
    sizes = np.asarray(sizes)
    present = sizes > 0
    bits, sizes = bits[present], sizes[present]
    counts = np.asarray(groups)[present]
    eligible = counts[:, 0].sum() - len(counts)
    metrics = dict(
        bpb=float(bits.sum() / sizes.sum()), molecules=len(sizes), bytes=int(sizes.sum()),
        groups=counts.sum(0).tolist(), mean_groups=counts.mean(0).tolist(),
        stage_two_rate=float((counts[:, 1].sum() - len(counts)) / max(eligible, 1)),
        internal_cuts=internal_cuts, overflow=overflow,
        motifs={motif: {key: {"bytes": int(n), "bpb": float(b/n) if n else None}
                        for key, b, n in zip(("inside", "flank"), motif_bits[i], motif_sizes[i])}
                for i, motif in enumerate(MOTIFS)},
    )
    return metrics, bits, sizes, counts


def paired(first, second):
    """Bootstrap differences by molecule, preserving pairs and each byte denominator."""
    _, bits_a, sizes_a, _ = first
    _, bits_b, sizes_b, _ = second
    rng = np.random.default_rng(353)
    rows = rng.integers(0, len(bits_a), (1000, len(bits_a)))
    deltas = bits_a[rows].sum(1)/sizes_a[rows].sum(1) - bits_b[rows].sum(1)/sizes_b[rows].sum(1)
    return dict(bpb_delta=first[0]["bpb"] - second[0]["bpb"],
                molecule_bootstrap_95=np.quantile(deltas, [0.025, 0.975]).tolist())


def make_counter(name):
    @jax.jit
    def count(params, inputs, internal, noise, parameter):
        rule = selector(name, internal, noise, parameter)
        _, _, starts, _ = forward(params, inputs, RATIOS, True, rule)
        return jnp.stack([jnp.maximum((stage >= 0).sum(1) - 1, 0).sum() for stage in starts])
    return count


def calibrate(params, function, data, noise, name, target, batch_size):
    low, high = 0.0, 1.0
    best = (math.inf, 0.5, 0.0)
    inputs, _, inside, _ = data
    for _ in range(10):
        threshold = (high + low) / 2
        value = eligible = 0
        for i in range(0, len(inputs), batch_size):
            sl = slice(i, i+batch_size)
            candidates, cuts = jax.device_get(function(
                params, inputs[sl], inside[sl], noise[sl], np.float32(threshold)
            ))
            eligible += int(candidates)
            value += int(cuts)
        seen = value / max(eligible, 1)
        best = min(best, (abs(seen-target), threshold, seen))
        if (seen < target) == (name in ("fixed", "random")):
            low = threshold
        else:
            high = threshold
    return best[1:]


def make_train(name, optimizer):
    @jax.jit
    def step(state, inputs, labels, inside, noise, parameter):
        params, opt = state

        def objective(p):
            frozen = jax.tree.map(jax.lax.stop_gradient, params)
            p = p | dict(embedding=frozen["embedding"],
                         blocks=(frozen["blocks"][0], *p["blocks"][1:]),
                         routers=(frozen["routers"][0], p["routers"][1]))
            _, nll, penalty, _, _ = prediction(p, inputs, labels, inside, noise, parameter, name)
            return nll + 4.0 * penalty

        grad = jax.grad(objective)(params)
        updates, opt = optimizer.update(grad, opt, params)
        new = optax.apply_updates(params, updates)
        # All policies see the same learned stage-one states and candidate cuts.
        new["embedding"] = params["embedding"]
        new["blocks"] = (params["blocks"][0], *new["blocks"][1:])
        new["routers"] = (params["routers"][0], new["routers"][1])
        return new, opt
    return step


def warm_timing(params, function, data, noise, parameter, batch_size):
    """Time a fixed set of six validation batches with inputs on device."""
    starts = np.linspace(0, len(noise) // batch_size - 1, 6, dtype=int) * batch_size
    work = []
    for start in starts:
        sl = slice(start, start + batch_size)
        work.append(jax.device_put((*[array[sl] for array in data[:3]], noise[sl],
                                    np.float32(parameter))))
    times = []
    for _ in range(4):
        started = time.perf_counter()
        for item in work:
            jax.block_until_ready(function(params, *item))
        times.append((time.perf_counter() - started) / len(work))
    return float(np.median(times[1:]))


def check_causality(params):
    original = "CCClC(=O)[nH]"
    modified = "CCClC#N"
    a, _, ia, _ = prepare([original, modified], 32, 2)
    noise = np.broadcast_to(np.random.default_rng(4).random((1, 32)).astype("float32"), a.shape)
    for name in POLICIES:
        def logits(x, s):
            rule = selector(name, s, noise, 1/3)
            return forward(params, x, RATIOS, True, rule)
        y, _, offsets, _ = jax.jit(logits)(a, ia)
        np.testing.assert_allclose(y[0, :6], y[1, :6], atol=2e-5)
        for stage in offsets:
            values = np.asarray(stage)
            np.testing.assert_array_equal(values[0][(values[0] >= 0) & (values[0] < 6)],
                                          values[1][(values[1] >= 0) & (values[1] < 6)])
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 31, 53))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0, help="Limit adaptation only.")
    args = parser.parse_args()
    if args.epochs < 1 or min(args.limit, args.train_limit) < 0 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Use positive epochs, distinct seeds, and a nonnegative limit.")
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.checkpoint, allow_pickle=False) as archive:
        config = json.loads(archive["json"].item())["signature"]
    if config["variant"] != "two_23":
        parser.error("Use a learned 2×→3× checkpoint.")
    source = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = {key: [r["smiles"] for r in rows] for key, rows in source["splits"].items()}
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    if digest != config["corpus"]:
        parser.error("Manifest corpus does not match the checkpoint.")
    optimizer = optax.adamw(config["learning_rate"])
    initial = initialize(config["seed"], config["width"], 2, True)
    (base, _), history = load_checkpoint(args.checkpoint, (initial, optimizer.init(initial)), config)
    print("Device", jax.devices(), "base epoch", len(history), flush=True)
    check_causality(base)
    train, valid = records["train"], records["validation"]
    if args.train_limit:
        order = np.random.default_rng(571).permutation(len(train))
        train = [train[i] for i in order[:args.train_limit]]
    if args.limit:
        rng = np.random.default_rng(391)
        train = [train[i] for i in rng.permutation(len(train))[:args.limit]]
        valid = [valid[i] for i in rng.permutation(len(valid))[:args.limit]]
    alternate, changed = alternate_smiles(valid, 739)
    size = config["batch_size"]
    length = max(config["length"], 16 * math.ceil((max(map(len, alternate)) + 1) / 16))
    train_data = prepare(train, length, size)
    val_data = prepare(valid, length, size)
    alt_data = prepare(alternate, length, size)
    subset = np.random.default_rng(862).choice(len(train), min(256, len(train)), replace=False)
    cal_data = prepare([train[i] for i in subset], length, size)
    vrng = np.random.default_rng(817)
    val_noise = vrng.random(val_data[0].shape, dtype=np.float32)
    cal_noise = vrng.random(cal_data[0].shape, dtype=np.float32)
    evaluators = {policy: make_eval(policy) for policy in POLICIES}
    target = evaluate(base, evaluators["learned"], cal_data, cal_noise, 0.5, size)[0]["stage_two_rate"]
    result = dict(base_config=config, base_epoch=len(history), checkpoint_sha256=hashlib.sha256(
        args.checkpoint.read_bytes()).hexdigest(), device=str(jax.devices()[0]), jax=jax.__version__,
        training_molecules=len(train), validation_molecules=len(valid), alternate_changed=changed,
        calibration_molecules=len(subset), target_stage_two_rate=target, causal_suffix_check=True,
        length=length, epochs=args.epochs, frozen={}, trained={},
        timing_batches=6, training_pad_multiple=64)
    file = args.output / "routing-results.json"
    baseline = evaluate(base, make_eval("learned", True), val_data, val_noise, 0.5, size)
    references = {}
    for policy in POLICIES:
        frozen = make_eval(policy, True)
        runs = []
        for draw in range(5 if policy == "random" else 1):
            noise = np.random.default_rng(410+draw).random(val_noise.shape, dtype=np.float32)
            tested = evaluate(base, frozen, val_data, noise, 0.5, size)
            np.testing.assert_array_equal(tested[3], baseline[3])
            runs.append(tested[0] | {"paired": paired(tested, baseline)})
        result["frozen"][policy] = runs
        print("Frozen", policy, [round(r["bpb"], 5) for r in runs], flush=True)
    write_json(file, result)
    for policy in POLICIES:
        result["trained"][policy] = {}
        function = evaluators[policy]
        counter = make_counter(policy)
        threshold, _ = calibrate(base, counter, cal_data, cal_noise, policy, target, size)
        step = make_train(policy, optimizer)
        for seed in args.seeds:
            state = base, optimizer.init(base)
            rng = np.random.default_rng(seed)
            training_times = []
            for epoch in range(args.epochs):
                order = rng.permutation(len(train))
                order = np.pad(order, (0, (-len(order)) % size), mode="wrap")
                started = time.perf_counter()
                noise = rng.random(train_data[0].shape, dtype=np.float32)
                for start in range(0, len(order), size):
                    batch = order[start:start+size]
                    longest = int((train_data[0][batch] != PAD).sum(1).max())
                    padded = min(length, 64 * math.ceil(longest / 64))
                    state = step(state, *(array[batch, :padded] for array in train_data[:3]), noise[batch, :padded],
                                 np.float32(threshold))
                jax.block_until_ready(state)
                training_times.append(time.perf_counter() - started)
            params = state[0]
            current, rate = calibrate(params, counter, cal_data, cal_noise, policy, target, size)
            canonical = evaluate(params, function, val_data, val_noise, current, size)
            randomized = evaluate(params, function, alt_data, val_noise, current, size)
            result["trained"][policy][str(seed)] = dict(training_seconds=training_times,
                train_parameter=threshold, eval_parameter=current, calibration_rate=rate,
                canonical=canonical[0], alternate=randomized[0], alternate_delta=paired(randomized, canonical),
                inference_seconds_per_batch=warm_timing(params, function, val_data, val_noise, current, size))
            if policy == "learned":
                references[seed] = canonical, randomized
            ref_canonical, ref_randomized = references[seed]
            np.testing.assert_array_equal(canonical[3][:, 0], ref_canonical[3][:, 0])
            np.testing.assert_array_equal(randomized[3][:, 0], ref_randomized[3][:, 0])
            row = result["trained"][policy][str(seed)]
            row["versus_learned"] = paired(canonical, ref_canonical)
            row["alternate_versus_learned"] = paired(randomized, ref_randomized)
            differences = canonical[3][:, 1] - ref_canonical[3][:, 1]
            row["chunk_count_comparison"] = dict(
                exact_fraction=float(np.mean(differences == 0)),
                within_one_fraction=float(np.mean(np.abs(differences) <= 1)))
            save_checkpoint(args.output / f"{policy}-{seed}.npz", state,
                            dict(policy=policy, seed=seed, parameter=current, base=config))
            write_json(file, result)
            print("Trained", policy, seed, round(canonical[0]["bpb"], 5),
                  round(canonical[0]["stage_two_rate"], 5), flush=True)


if __name__ == "__main__":
    main()
