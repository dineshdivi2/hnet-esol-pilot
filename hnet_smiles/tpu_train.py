"""Run and resume the JAX SMILES chunking experiment on CPU or TPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .corpus import batches, manifest
from .tpu_model import BOS, EOS, PAD, forward, initialize, objective
from mol_reconstruction.data import dataset_sources, write_json

VARIANTS = {
    "byte": ((), False),
    "fixed_2": ((2,), False),
    "one_2": ((2,), True),
    "one_3": ((3,), True),
    "one_4": ((4,), True),
    "fixed_23": ((2, 3), False),
    "two_23": ((2, 3), True),
    "two_32": ((3, 2), True),
}


def encode(strings, batch_size, length):
    inputs = np.full((batch_size, length), PAD, dtype=np.int32)
    targets = np.zeros_like(inputs)
    for index, text in enumerate(strings):
        raw = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        if len(raw) >= length:
            raise ValueError("Sequence exceeds the configured length.")
        inputs[index, :len(raw) + 1] = [BOS, *raw]
        targets[index, :len(raw) + 1] = [*raw, EOS]
    return inputs, targets


def save_checkpoint(path, state, metadata):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, json=json.dumps(metadata),
                            *[np.asarray(x) for x in jax.tree.leaves(state)])
    temporary.replace(path)


def load_checkpoint(path, template, signature):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["json"].item())
        if metadata["signature"] != signature:
            raise ValueError(f"Checkpoint configuration changed: {path}")
        leaves, tree = jax.tree.flatten(template)
        state = jax.tree.unflatten(tree, [jnp.asarray(archive[f"arr_{i}"]) for i in range(len(leaves))])
    return state, metadata["history"]


def evaluate(step, params, strings, batch_size, length, stage_count, example_limit=8):
    nats, bytes_seen = 0.0, 0
    spans = [[] for _ in range(stage_count)]
    counts = [[] for _ in range(stage_count)]
    input_positions = [0] * stage_count
    overflow = [0] * stage_count
    examples = []
    for texts in batches(strings, batch_size):
        batch_nats, batch_bytes, offsets, overflows = jax.device_get(
            step(params, *encode(texts, batch_size, length))
        )
        nats += float(batch_nats)
        bytes_seen += int(batch_bytes)
        for stage, value in enumerate(overflows):
            overflow[stage] += int(value)
        for row, text in enumerate(texts):
            raw_length = len(text.encode("utf-8"))
            row_offsets = []
            previous_count = raw_length + 1
            for stage, positions in enumerate(offsets):
                valid = positions[row][positions[row] >= 0]
                input_positions[stage] += previous_count
                previous_count = len(valid)
                counts[stage].append(previous_count)
                row_offsets.append(valid.tolist())
                # Model position 0 is BOS. Translate starts to byte offsets.
                byte_starts = np.maximum(valid - 1, 0)
                spans[stage].extend(np.diff(np.append(byte_starts, raw_length)).tolist())
            if stage_count and (example_limit is None or len(examples) < example_limit):
                examples.append({"smiles": text, "starts_including_bos": row_offsets})
    return {
        "bits_per_byte": nats / (bytes_seen * math.log(2)),
        "raw_bytes": bytes_seen,
        "molecules": len(strings),
        "stages": [
            {"average_groups": float(np.mean(counts[i])),
             "groups_p10_p50_p90": np.percentile(counts[i], [10, 50, 90]).tolist(),
             "raw_bytes_per_chunk": bytes_seen / sum(counts[i]),
             "bytes_per_chunk_p10_p50_p90": np.percentile(spans[i], [10, 50, 90]).tolist(),
             "input_positions_per_chunk": input_positions[i] / sum(counts[i]),
             "dropped_boundary_proposals": overflow[i]}
            for i in range(stage_count)
        ],
        "examples": examples,
    }


def sanity(length, width):
    """Check future-token isolation and LM gradients into both routers."""
    texts = ["CCCC(=O)O", "CCO", "CC(O)Cc1ccccc1", "O=C(O)C1CC1", "ClC=CBr", "CCN(CC)CC"]
    a, targets = encode(texts, len(texts), length)
    b = a.copy()
    b[0, 5:8] = [70, 65, 80]
    ratios = (2, 3)
    params = initialize(17, width, len(ratios), True)
    predict = jax.jit(lambda p, x: forward(p, x, ratios, True))
    first, _, offsets, _ = predict(params, a)
    second, *_ = predict(params, b)
    np.testing.assert_allclose(first[0, :5], second[0, :5], atol=1e-5)
    for stage in offsets:
        stage = np.asarray(stage)
        assert np.all(stage[:, 0] == 0)
        for row in stage:
            assert np.all(np.diff(row[row >= 0]) > 0)
    gradient = jax.jit(jax.grad(lambda p: objective(p, a, targets, ratios, True, 0)[0]))(params)
    norms = [float(jnp.sqrt(sum((w ** 2).sum() for w in router))) for router in gradient["routers"]]
    if not all(math.isfinite(norm) and norm > 0 for norm in norms):
        raise AssertionError(f"Expected nonzero next-byte gradients at both routers: {norms}")
    print(f"Causal prefix check passed. Next-byte router gradient norms: {norms}", flush=True)
    return norms


def train_variant(name, records, args, length, corpus_digest):
    ratios, learned = VARIANTS[name]
    params = initialize(args.seed, args.width, len(ratios), learned)
    optimizer = optax.adamw(args.learning_rate)
    state = (params, optimizer.init(params))
    signature = dict(version=1, corpus=corpus_digest, variant=name, batch_size=args.batch_size,
                     width=args.width, length=length, seed=args.seed,
                     learning_rate=args.learning_rate, budget_weight=args.budget_weight)
    if args.bucket:
        signature["bucket"] = args.bucket
    checkpoint = args.output / f"{name}.npz"
    history = []
    if checkpoint.exists():
        state, history = load_checkpoint(checkpoint, state, signature)
        print(f"{name} resumed at epoch {len(history)}", flush=True)

    @jax.jit
    def train_step(state, inputs, targets):
        params, opt_state = state
        grad = jax.grad(lambda p: objective(
            p, inputs, targets, ratios, learned, args.budget_weight
        )[0])(params)
        updates, opt_state = optimizer.update(grad, opt_state, params)
        return optax.apply_updates(params, updates), opt_state

    @jax.jit
    def eval_step(params, inputs, targets):
        return objective(params, inputs, targets, ratios, learned, 0)[1]

    best = args.output / f"{name}-best.npz"
    diagnostic_rows = None
    if args.bond_audit_every and ratios:
        diagnostic_rows = random.Random(991).sample(
            records["validation"], min(args.bond_audit_size, len(records["validation"]))
        )
    for epoch in range(len(history) + 1, args.epochs + 1):
        started = time.perf_counter()
        for texts in batches(records["train"], args.batch_size, seed=args.seed + epoch):
            padded_length = length
            if args.bucket:
                longest = max(len(text.encode("utf-8")) for text in texts)
                padded_length = min(length, (longest + args.bucket) // args.bucket * args.bucket)
            state = train_step(state, *encode(texts, args.batch_size, padded_length))
        jax.block_until_ready(state)
        seconds = time.perf_counter() - started
        valid = evaluate(eval_step, state[0], records["validation"], args.batch_size, length, len(ratios))
        improved = not history or valid["bits_per_byte"] < min(row["validation_bpb"] for row in history)
        history.append({"epoch": epoch, "train_seconds": seconds, "validation_bpb": valid["bits_per_byte"]})
        if diagnostic_rows and (epoch % args.bond_audit_every == 0 or epoch == args.epochs):
            from .bond_audit import audit, rows_from_examples

            sampled = evaluate(eval_step, state[0], diagnostic_rows, args.batch_size,
                               length, len(ratios), example_limit=None)
            diagnostic = audit(rows_from_examples(name, sampled["examples"]), draws=4)
            diagnostic.update(epoch=epoch, corpus=corpus_digest,
                              validation_bpb=valid["bits_per_byte"],
                              sample_bpb=sampled["bits_per_byte"], stages=sampled["stages"],
                              sample_sha256=hashlib.sha256(json.dumps(diagnostic_rows).encode()).hexdigest())
            write_json(args.output / f"{name}-bond-audit-epoch-{epoch:04d}.json", diagnostic)
        metadata = dict(signature=signature, history=history)
        if improved:
            save_checkpoint(best, state, metadata)
        save_checkpoint(checkpoint, state, metadata)
        print(f"{name} epoch {epoch} validation BPB={valid['bits_per_byte']:.4f} train={seconds:.1f}s", flush=True)

    (params, _), best_history = load_checkpoint(best, state, signature)
    report = dict(config=signature, device=str(jax.devices()[0]), jax_version=jax.__version__,
                  parameter_count=sum(p.size for p in jax.tree.leaves(params)),
                  best_epoch=len(best_history), history=history)
    for split in ("validation", "test") if args.test else ("validation",):
        report[split] = evaluate(eval_step, params, records[split], args.batch_size, length, len(ratios))
    write_json(args.output / f"{name}.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--bucket", type=int, default=0, help="Optional training padding multiple.")
    parser.add_argument("--bond-audit-every", type=int, default=0,
                        help="Run a sampled bond audit at this epoch interval and the final epoch.")
    parser.add_argument("--bond-audit-size", type=int, default=64,
                        help="Number of validation molecules in the fixed diagnostic sample.")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--budget-weight", type=float, default=2.0)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--require-tpu", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.width) < 1 or args.width % 4 or min(args.limit, args.bucket) < 0:
        parser.error("Expected positive epochs, batch size and width divisible by four, and nonnegative limit.")
    if args.bond_audit_every < 0 or args.bond_audit_size < 1:
        parser.error("Bond audit interval must be nonnegative and sample size must be positive.")
    print(f"JAX {jax.__version__}, devices {jax.devices()}", flush=True)
    if args.require_tpu and jax.default_backend() != "tpu":
        parser.error("Select a TPU runtime and confirm JAX sees it.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.check:
        write_json(args.output / "sanity.json", {"router_gradient_norms": sanity(16, args.width),
                                                 "causal_prefix": True, "device": str(jax.devices()[0])})
    path = args.output / "manifest.json"
    if not path.exists():
        write_json(path, manifest(dataset_sources(args.data_dir)))
    source = json.loads(path.read_text(encoding="utf-8"))
    records = {split: [row["smiles"] for row in values] for split, values in source["splits"].items()}
    if args.limit:
        for split, values in records.items():
            random.Random(args.seed).shuffle(values)
            records[split] = values[:args.limit]
    length = 16 * math.ceil((1 + max(len(text.encode("utf-8")) for texts in records.values() for text in texts)) / 16)
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    print(f"Corpus sizes: {[(k, len(v)) for k, v in records.items()]}; padded length {length}", flush=True)
    for name in args.variants:
        train_variant(name, records, args, length, digest)


if __name__ == "__main__":
    main()
