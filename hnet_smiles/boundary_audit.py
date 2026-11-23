"""Audit SMILES boundary traces against controls with identical cut counts."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import re

TOKEN = re.compile(
    r"(?P<atom>\[[^\[\]]+\]|Br|Cl|[BCNOPSFIbcnops*])|"
    r"(?P<ring>%[0-9]{2}|[0-9])|(?P<bond>[-=#$:/\\])|(?P<branch>[()])|(?P<dot>\.)"
)
MOTIFS = ("C(=O)O", "[nH]", "c1ccccc1", "C(F)(F)F")


def lex(smiles):
    """Tokenize the ASCII OpenSMILES subset used by the validation manifest."""
    if not smiles.isascii():
        raise ValueError("Expected ASCII SMILES.")
    matches = list(TOKEN.finditer(smiles))
    if "".join(m[0] for m in matches) != smiles:
        raise ValueError(f"Unsupported SMILES syntax: {smiles}")
    return [(m.start(), m.end(), m.lastgroup) for m in matches]


def cuts_from_starts(starts, length):
    if not starts or starts[0] != 0 or starts != sorted(set(starts)) or starts[-1] > length:
        raise ValueError("Invalid model offsets.")
    # Drop the BOS-only chunk. The raw byte at model position 1 starts at zero.
    return [i - 1 for i in starts if i > 1]


def balanced(gaps, count):
    """Space cuts in the rank of available positions with no duplicate cuts."""
    return [gaps[(i * (len(gaps) + 1)) // (count + 1) - 1] for i in range(1, count + 1)]


def motif_occurrences(smiles, tokens):
    edges = {0, *(end for _, end, _ in tokens)}
    return [(motif, match.start(), match.start() + len(motif))
            for motif in MOTIFS
            for match in re.finditer(f"(?={re.escape(motif)})", smiles)
            if match.start() in edges and match.start() + len(motif) in edges]


def measure(smiles, cuts, tokens, atom_inside, motifs):
    edges = [0, *cuts, len(smiles)]
    counts = Counter(cuts=len(cuts), atom_internal_cuts=len(set(cuts) & atom_inside))
    lengths, chunks, motif_counts = Counter(), [], defaultdict(Counter)
    ends = [end for _, end, _ in tokens]
    for start, end in zip(edges, edges[1:]):
        overlap = []
        for i in range(bisect_right(ends, start), len(tokens)):
            a, b, kind = tokens[i]
            if a >= end:
                break
            overlap.append((a, b, kind))
        atoms = sum(kind == "atom" and start <= a and b <= end for a, b, kind in overlap)
        partial = any(a < start or b > end for a, b, _ in overlap)
        split_atom = start in atom_inside or end in atom_inside
        lengths[end - start] += 1
        counts["chunks"] += 1
        counts["syntax_only"] += atoms == 0 and not partial
        counts["multi_atom_intact"] += atoms >= 2 and not partial
        if end - start <= 4:
            counts["small_chunks"] += 1
            bucket = ("split_atom" if split_atom else "split_syntax" if partial else
                      "intact_atom" if atoms else "syntax_only")
            counts[f"small_{bucket}"] += 1
        chunks.append(smiles[start:end])
    for motif, start, end in motifs:
        values = motif_counts[motif]
        values["occurrences"] += 1
        contained = bisect_right(edges, start) == bisect_right(edges, end - 1)
        values["contained"] += contained
        values["exact"] += contained and start in edges and end in edges
    for values in motif_counts.values():
        values["molecules"] = 1
        values["molecules_contained"] = int(values["contained"] > 0)
        values["molecules_exact"] = int(values["exact"] > 0)
    return counts, lengths, motif_counts, chunks


def audit(runs, repetitions, seed):
    rng = random.Random(seed)
    report, export = {}, []
    for name, rows in sorted(runs.items()):
        stage_count = len(rows[0]["starts_including_bos"])
        report[name] = []
        for stage in range(stage_count):
            totals = defaultdict(Counter)
            length_totals = defaultdict(Counter)
            motif_totals = defaultdict(lambda: defaultdict(Counter))
            recurring = defaultdict(set)
            expected_cuts = Fraction()
            for row in rows:
                smiles = row["smiles"]
                tokens = lex(smiles)
                inside = {i for start, end, kind in tokens if kind == "atom"
                          for i in range(start + 1, end)}
                motifs = motif_occurrences(smiles, tokens)
                cuts = cuts_from_starts(row["starts_including_bos"][stage], len(smiles))
                gaps = (cuts_from_starts(row["starts_including_bos"][stage - 1], len(smiles))
                        if stage else list(range(1, len(smiles))))
                if not set(cuts) <= set(gaps):
                    raise ValueError(f"Stage {stage + 1} contains a new boundary.")
                if gaps:
                    expected_cuts += Fraction(len(cuts) * len(inside.intersection(gaps)), len(gaps))
                fixed = balanced(gaps, len(cuts))
                methods = [("observed", cuts), ("matched_fixed", fixed)]
                methods += [("matched_random", sorted(rng.sample(gaps, len(cuts))))
                            for _ in range(repetitions)]
                export_row = dict(variant=name, stage=stage + 1, smiles=smiles,
                                  starts_including_bos=row["starts_including_bos"][stage],
                                  available_cuts=gaps)
                for method, positions in methods:
                    counts, lengths, matches, chunks = measure(smiles, positions, tokens, inside, motifs)
                    totals[method].update(counts)
                    length_totals[method].update(lengths)
                    for motif, values in matches.items():
                        motif_totals[method][motif].update(values)
                    if method == "observed":
                        for chunk in chunks:
                            if len(chunk) >= 5:
                                recurring[chunk].add(smiles)
                    if method != "matched_random":
                        export_row[method] = dict(cuts=positions, substrings=chunks, lengths=list(map(len, chunks)))
                export.append(export_row)
            comparisons = {}
            for method, counts in totals.items():
                denominator = repetitions if method == "matched_random" else 1
                comparisons[method] = {
                    "counts": {key: value / denominator for key, value in counts.items()},
                    "lengths": {k: v / denominator for k, v in sorted(length_totals[method].items())},
                    "motifs": {motif: {key: value / denominator for key, value in values.items()}
                               for motif, values in motif_totals[method].items()},
                }
            common = sorted(((k, len(v)) for k, v in recurring.items() if len(v) > 1),
                            key=lambda x: (-x[1], -len(x[0]), x[0]))[:20]
            report[name].append(dict(stage=stage + 1, molecules=len(rows), methods=comparisons,
                                     random_atom_cuts_expected=float(expected_cuts), recurrent_chunks=common))
    return report, export


def traces(checkpoints, manifest_path):
    """Run the existing model on validation using the checkpoint configuration."""
    import jax
    import numpy as np
    import optax
    from .tpu_model import initialize, objective
    from .tpu_train import VARIANTS, evaluate, load_checkpoint

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = {split: [row["smiles"] for row in rows] for split, rows in manifest["splits"].items()}
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    reports = {}
    for variant, (ratios, learned) in VARIANTS.items():
        path = checkpoints / f"{variant}-best.npz"
        with np.load(path, allow_pickle=False) as archive:
            config = json.loads(archive["json"].item())["signature"]
        if config["corpus"] != digest:
            raise ValueError(f"Checkpoint corpus differs: {path}")
        params = initialize(config["seed"], config["width"], len(ratios), learned)
        optimizer = optax.adamw(config["learning_rate"])
        (params, _), history = load_checkpoint(path, (params, optimizer.init(params)), config)
        step = jax.jit(lambda p, x, y: objective(p, x, y, ratios, learned, 0)[1])
        result = evaluate(step, params, records["validation"], config["batch_size"],
                          config["length"], len(ratios), example_limit=None)
        reports[variant] = dict(validation=result, config=config, checkpoint_epoch=len(history),
                                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoints", type=Path)
    source.add_argument("--saved-results", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=64)
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args()
    if args.repetitions < 1 or (args.checkpoints and not args.manifest):
        parser.error("Expected positive repetitions and a manifest for checkpoint replay.")
    reports = (traces(args.checkpoints, args.manifest) if args.checkpoints else
               json.loads(args.saved_results.read_text(encoding="utf-8"))["sweep"])
    results, export = audit({name: r["validation"]["examples"] for name, r in reports.items()
                             if r["validation"]["examples"]}, args.repetitions, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "boundaries.jsonl").open("w", encoding="utf-8") as stream:
        for row in export:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    summary = dict(method="checkpoint replay" if args.checkpoints else "saved examples",
                   seed=args.seed, repetitions=args.repetitions, audit=results,
                   runs={key: {k: v for k, v in r.items() if k != "validation"} |
                         {"validation_bpb": r["validation"]["bits_per_byte"]}
                         for key, r in reports.items()})
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {len(export)} molecule-stage records from {len(results)} chunked variants.")


if __name__ == "__main__":
    main()
