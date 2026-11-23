"""Run the matched masked-reconstruction experiment and resume at epoch boundaries."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from rdkit import rdBase

from .data import batch_graphs, corrupt, dataset_sources, graph_from_smiles, prepare_manifest, write_json
from .evaluation import calibrate_bonds, draw_examples, evaluate
from .model import METHODS, MoleculeAutoencoder, reconstruction_loss


def make_batches(records, batch_size, seed, atom_rate, bond_rate, shuffle=False):
    order = list(range(len(records)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        examples = [corrupt(records[i], seed * 1_000_003 + i, atom_rate, bond_rate)
                    for i in order[start:start + batch_size]]
        visible, targets = batch_graphs(examples)
        yield visible, targets, examples


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_method(method, data, settings, run_dir, device, epochs):
    torch.manual_seed(settings["seed"])
    model = MoleculeAutoencoder(method, settings["width"], settings["max_atoms"], settings["keep"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    checkpoint = run_dir / f"{method}.pt"
    identity = {**settings, "method": method}
    state = {"identity": identity, "epoch": 0, "history": [], "best_loss": float("inf"), "best_model": None}
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["epoch"] > epochs:
            raise ValueError(f"Incompatible checkpoint {checkpoint}. Use a new output folder or restore its settings.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])

    def batches(split, seed_shift, shuffle=False):
        return make_batches(data[split], settings["batch_size"], settings["seed"] + seed_shift,
                            settings["atom_rate"], settings["bond_rate"], shuffle)

    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    for epoch in range(state["epoch"] + 1, epochs + 1):
        model.train()
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        for visible, targets, _ in batches("train", epoch, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            loss = reconstruction_loss(model(visible.to(device)), targets, settings["budget_weight"])
            loss.backward()
            optimizer.step()
        sync(device)
        train_time = time.perf_counter() - started
        memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        valid = evaluate(model, batches("validation", 100_000), device)
        state["history"].append({"epoch": epoch, "device": device_name, "training_seconds": train_time,
                                 "peak_gpu_bytes": memory, "validation": valid})
        if valid["loss"] < state["best_loss"]:
            state.update(best_loss=valid["loss"], best_epoch=epoch,
                         best_model={name: value.detach().cpu().clone() for name, value in model.state_dict().items()})
        state.update(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict())
        save_checkpoint(checkpoint, state)
        print(f"{method} epoch {epoch}/{epochs} validation loss={valid['loss']:.4f}", flush=True)

    model.load_state_dict(state["best_model"])
    threshold = calibrate_bonds(model, batches("validation", 100_000), device)
    validation = evaluate(model, batches("validation", 100_000), device, graph_metrics=True, bond_threshold=threshold)
    raw_test = evaluate(model, batches("test", 200_000), device, graph_metrics=True)
    test = raw_test if threshold is None else evaluate(
        model, batches("test", 200_000), device, graph_metrics=True, bond_threshold=threshold)
    draw_examples(model, batches("test", 200_000), device, run_dir / f"{method}.png", bond_threshold=threshold)
    peaks = [entry["peak_gpu_bytes"] for entry in state["history"] if entry["peak_gpu_bytes"] is not None]
    result = {"parameters": sum(parameter.numel() for parameter in model.parameters()),
              "best_epoch": state["best_epoch"], "history": state["history"], "validation": validation, "test": test,
              "bond_threshold": threshold, "raw_test": raw_test,
              "training_seconds": sum(entry["training_seconds"] for entry in state["history"]),
              "peak_gpu_bytes": max(peaks) if peaks else None}
    write_json(run_dir / f"{method}.json", result)
    return result


def run(args):
    device = torch.device(args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if not all(0 < value <= 1 for value in (args.keep, args.atom_rate, args.bond_rate)):
        raise ValueError("Keep fraction and mask rates must be in (0, 1].")
    if not all(value > 0 for value in (args.epochs, args.batch_size, args.width, args.max_atoms, args.learning_rate)):
        raise ValueError("Epochs, batch size, width, max atoms and learning rate must be positive.")
    if args.width % 4:
        raise ValueError("Width must be divisible by four.")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_file = args.output / "manifest.json"
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if manifest["version"] != 1 or manifest["max_atoms"] != args.max_atoms or manifest["rdkit"] != rdBase.rdkitVersion:
            raise ValueError("The saved manifest uses a different schema, RDKit version, or maximum atom count.")
    else:
        manifest = prepare_manifest(dataset_sources(args.data_dir), args.max_atoms)
        write_json(manifest_file, manifest)

    data, selected = {}, {}
    for offset, (split, limit) in enumerate(zip(("train", "validation", "test"), args.limits)):
        rows = list(manifest["splits"][split])
        random.Random(args.seed + offset).shuffle(rows)
        selected[split] = [row["smiles"] for row in (rows[:limit] if limit else rows)]
        data[split] = [graph_from_smiles(smiles, include_groups=split != "train") for smiles in selected[split]]
    settings = {field: getattr(args, field) for field in ("seed", "width", "batch_size", "max_atoms", "keep",
                                                        "atom_rate", "bond_rate", "budget_weight", "learning_rate")}
    settings["selection_sha256"] = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()
    settings["manifest_sha256"] = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    settings["version"] = 1
    selection_file = args.output / "selection.json"
    if selection_file.exists() and json.loads(selection_file.read_text(encoding="utf-8")) != selected:
        raise ValueError("The saved selection differs. Use a new output folder for this experiment.")
    write_json(selection_file, selected)
    sizes = {split: len(graphs) for split, graphs in data.items()}
    print(f"Device: {device}; evaluated split sizes: {sizes}", flush=True)
    results = {method: run_method(method, data, settings, args.output, device, args.epochs) for method in METHODS}
    summary = {"config": settings, "split_sizes": sizes, "methods": results}
    write_json(args.output / "metrics.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reconstruction-run"))
    parser.add_argument("--device", default="auto", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--max-atoms", type=int, default=64)
    parser.add_argument("--keep", type=float, default=0.6)
    parser.add_argument("--atom-rate", type=float, default=0.25)
    parser.add_argument("--bond-rate", type=float, default=0.15)
    parser.add_argument("--budget-weight", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--limits", type=int, nargs=3, default=(512, 96, 96), metavar=("TRAIN", "VALIDATION", "TEST"),
                        help="Use zero for a complete split.")
    args = parser.parse_args()
    if min(args.limits) < 0:
        parser.error("limits must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()
