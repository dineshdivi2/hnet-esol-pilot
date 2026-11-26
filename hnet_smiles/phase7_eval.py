"""Evaluate Phase 7 caches on CPU without loading a backbone."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .phase7_data import MODELS, STRUCTURAL_BINARY, digest, label_order, save_json


def score(y, predictions, binary, minimum):
    y = np.asarray(y)
    if len(y) < 2 or (binary and min(np.count_nonzero(y == 0), np.count_nonzero(y == 1)) < minimum):
        return None
    return float(roc_auc_score(y, predictions) if binary else np.sqrt(mean_squared_error(y, predictions)))


def predict(head, x, binary):
    return head.predict_proba(x)[:, 1] if binary else head.predict(x)


def fit(x, y, val, labels, binary, kind, options, seed, minimum):
    if score(y, np.zeros(len(y)), binary, minimum) is None or score(labels, np.zeros(len(labels)), binary, minimum) is None:
        return None, None
    best, selected = math.inf, None
    for alpha in options:
        if kind == "mlp":
            estimator = MLPClassifier if binary else MLPRegressor
            probe = estimator(hidden_layer_sizes=(32,), alpha=alpha, max_iter=200, random_state=seed)
        elif binary:
            probe = LogisticRegression(C=1 / alpha, max_iter=1000, random_state=seed)
        else:
            probe = Ridge(alpha=alpha)
        if not binary and kind == "mlp":
            probe = TransformedTargetRegressor(regressor=probe, transformer=StandardScaler())
        head = make_pipeline(StandardScaler(), probe)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            head.fit(x, y)
        metric = score(labels, predict(head, val, binary), binary, minimum)
        objective = -metric if binary else metric
        if objective < best:
            best = objective
            selected = (head, dict(alpha=alpha, validation=metric, converged=not any(
                issubclass(item.category, ConvergenceWarning) for item in caught)))
    return selected


def load_cache(path, model, sha, rows, corpus_sha256):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        ident = meta["checkpoint"]
        if (meta["protocol_sha256"] != sha or ident["epoch"] != 5 or ident["identity"]["model"] != model
                or ident["identity"]["manifest_sha256"] != corpus_sha256):
            raise ValueError(f"{model}: checkpoint or protocol mismatch")
        arrays = {key: data[key] for key in data.files if key != "metadata"}
    names = {key.removeprefix("p128__") for key in arrays if key.startswith("p128__")}
    if not names or set(arrays) != {f"{space}__{name}" for name in names for space in ("p128", "native")}:
        raise ValueError(f"{model}: incomplete cache")
    for key, x in arrays.items():
        if x.ndim != 2 or x.shape[0] != rows or (key.startswith("p128__") and x.shape[1] != 128) or not np.isfinite(x).all():
            raise ValueError(f"{model}: invalid cache tensor {key}")
    return meta, arrays


def geometry(x, index, variants, queries):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norm, 1e-12)
    by_dataset = {}
    for dataset, groups in variants.items():
        if not groups:
            continue
        canon = [index[text] for text in groups]
        cosines = []
        cross = []
        ranks = []
        for i, (_, views) in enumerate(groups.items()):
            scores = x[[index[v] for v in views[1:]]] @ x[canon].T
            cosines.extend(scores[:, i])
            if len(canon) > 1:
                cross.extend(np.delete(scores, i, axis=1).ravel())
            ranks.extend(1 + (np.delete(scores, i, axis=1) >= scores[:, i, None]).sum(axis=1))
        by_dataset[dataset] = dict(molecules=len(groups), within_cosine=float(np.mean(cosines)),
                                   between_cosine=float(np.mean(cross)) if cross else None,
                                   retrieval_top1=float(np.mean(np.asarray(ranks) == 1)))
    hard = []
    for q in queries:
        scores = x[[index[q["canonical"]], *[index[t] for t in q["negatives"]]]] @ x[index[q["alternate"]]]
        near = max(q["negative_histogram_cosines"]) >= q["positive_histogram_cosine"] - .01
        hard.append((1 + int(np.count_nonzero(scores[1:] >= scores[0])), near))
    return dict(views=by_dataset, structural={name: dict(queries=len(ranks),
                top1=float(np.mean(np.asarray(ranks) == 1)), mrr=float(np.mean(1 / np.asarray(ranks)))) if ranks else None
                for name, ranks in (("all", [r for r, _ in hard]), ("near_tie", [r for r, t in hard if t]))})


def probes(spec, x, index, *, native):
    config = spec["config"]
    structure = {"kind": "mixed", "splits": spec["structure"],
                 "tasks": sorted({key for rows in spec["structure"].values() for row in rows for key in row["labels"]})}
    results = []
    for dataset, benchmark in (spec["datasets"] | {"structure": structure}).items():
        for task in benchmark["tasks"]:
            binary = benchmark["kind"] == "classification" or (dataset == "structure" and task in STRUCTURAL_BINARY)
            minimum = config["minimum_class_count"]
            test = [row for row in benchmark["splits"]["test"] if task in row["labels"]]
            validation = [row for row in benchmark["splits"]["validation"] if task in row["labels"]]
            train = benchmark["splits"]["train"]
            def vectors(rows):
                return x[[index[row["smiles"]] for row in rows]], np.array([row["labels"][task] for row in rows])
            v, vy = vectors(validation)
            t, ty = vectors(test)
            strict = np.array([not row["pretraining_scaffold_seen"] for row in test], dtype=bool)
            variants = [(j, views[1:]) for j, row in enumerate(test)
                        if (views := spec["robustness"].get(dataset, {}).get(row["smiles"]))]
            for kind in (["linear"] if native or dataset == "structure" else config["heads"]):
                for seed in (config["seeds"][:1] if native or dataset == "structure" else config["seeds"]):
                    orders = benchmark.get("label_orders", {}).get(task, {})
                    ordered = orders.get(str(seed))
                    if ordered is None:
                        ordered = label_order(train, task, binary, seed)
                    fractions = config["fractions"] if kind == "linear" and dataset != "structure" and not native else [1.]
                    for fraction in fractions:
                        count = math.ceil(len(ordered) * fraction)
                        tx, target = vectors([train[i] for i in ordered[:count]])
                        head, selected = fit(tx, target, v, vy, binary, kind, config["regularization"], seed, minimum)
                        row = dict(dataset=dataset, task=task, seed=seed, fraction=fraction, head=kind,
                                   metric="auroc" if binary else "rmse", labels=count, test_count=len(test),
                                   strict_test_count=int(strict.sum()), out_of_scaffold_train_count=sum(
                                       not train[i]["pretraining_scaffold_seen"] for i in ordered[:count]),
                                   out_of_scaffold_validation_count=sum(not item["pretraining_scaffold_seen"] for item in validation))
                        if head is None:
                            results.append(row | {"status": "insufficient_labels_or_classes"})
                            continue
                        estimates = predict(head, t, binary) if len(t) else np.array([])
                        metric = score(ty, estimates, binary, minimum)
                        row.update(status="complete" if metric is not None else "insufficient_test_labels_or_classes",
                                   test=metric, pretraining_scaffold_unseen_test=score(ty[strict], estimates[strict], binary, minimum),
                                   selection=selected)
                        if fraction == 1 and kind == "linear" and variants:
                            indices = [i for i, _ in variants]
                            alternate = np.array([[index[s] for s in views] for _, views in variants])
                            alt = predict(head, x[alternate.ravel()], binary).reshape(alternate.shape)
                            changes = alt - estimates[indices, None]
                            row["robustness"] = dict(molecules=len(indices), views=alt.shape[1],
                                mean_prediction_variance=float(np.mean(np.var(np.column_stack((estimates[indices], alt)), axis=1))),
                                mean_absolute_change=float(np.mean(np.abs(changes))),
                                canonical_error=score(ty[indices], estimates[indices], binary, minimum),
                                alternate_error=[score(ty[indices], preds, binary, minimum) for preds in alt.T])
                        results.append(row)
    return results


def strict_scaffold_probes(spec, x, index):
    """Refit the primary readout on the unseen subset of every split."""
    config = spec["config"]
    rows = []
    for dataset, benchmark in spec["datasets"].items():
        binary = benchmark["kind"] == "classification"
        minimum = config["minimum_class_count"]
        for task in benchmark["tasks"]:
            groups = {split: [r for r in values if task in r["labels"] and not r["pretraining_scaffold_seen"]]
                      for split, values in benchmark["splits"].items()}
            matrices = {split: (x[[index[r["smiles"]] for r in group]],
                                np.array([r["labels"][task] for r in group])) for split, group in groups.items()}
            tx, ty = matrices["train"]
            vx, vy = matrices["validation"]
            ex, ey = matrices["test"]
            head, selected = fit(tx, ty, vx, vy, binary, "linear", config["regularization"],
                                 config["seeds"][0], minimum)
            metric = score(ey, predict(head, ex, binary), binary, minimum) if head is not None and len(ex) else None
            rows.append(dict(dataset=dataset, task=task, split_counts={k:len(v) for k,v in groups.items()},
                             metric="auroc" if binary else "rmse", test=metric, selection=selected,
                             status="complete" if metric is not None else "insufficient_labels_or_classes"))
    return rows


def run(protocol, cache, output):
    raw = protocol.read_bytes()
    spec = json.loads(raw)
    if spec["schema"] != 1 or spec["config"]["checkpoint_run"] != "chembl36-million-01":
        raise ValueError("Expected the original 1M Phase 7 protocol")
    sha = digest(raw)
    status = json.loads((cache / "status.json").read_bytes())
    if status["status"] != "complete" or status["models_completed"] != len(MODELS) or status["protocol_sha256"] != sha:
        raise ValueError("Extraction is incomplete or belongs to another protocol")
    index = {t: i for i, t in enumerate(spec["texts"])}
    histograms = np.stack([np.bincount(np.frombuffer(text.encode(), dtype=np.uint8), minlength=256)
                           for text in spec["texts"]]).astype(np.float32)
    report = dict(protocol_sha256=sha, config=spec["config"], models={},
                  audits={k: dict(before_split=v.get("audit", v.get("filters", {})), splits=v["post_filter_audit"])
                          for k, v in spec["datasets"].items()},
                  byte_histogram=geometry(histograms, index, {}, spec["hard_queries"])["structural"],
                  hard_queries=len(spec["hard_queries"]))
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for model in MODELS:
            meta, arrays = load_cache(cache / f"{model}.npz", model, sha, len(index), spec["corpus_sha256"])
            readouts = {}
            for key, x in sorted(arrays.items()):
                native = key.startswith("native__")
                readouts[key] = dict(probes=probes(spec, x, index, native=native),
                                     geometry=geometry(x, index, spec["robustness"], spec["hard_queries"]))
                if key == "p128__multiscale_mean":
                    readouts[key]["strict_scaffold_refits"] = strict_scaffold_probes(spec, x, index)
            report["models"][model] = dict(metadata=meta, readouts=readouts)
            save_json(output / "metrics.json", report)
            print(f"Evaluated {model} on CPU", flush=True)
    report["matched_seed_differences"] = matched_differences(report["models"])
    save_json(output / "metrics.json", report)
    figures(report, output)
    return report


def matched_differences(models):
    lookup = {}
    for model, entry in models.items():
        for row in entry["readouts"].get("p128__multiscale_mean", {}).get("probes", []):
            if row["dataset"] != "structure" and row["head"] == "linear" and row.get("test") is not None:
                key = tuple(row[k] for k in ("dataset", "task", "fraction", "seed", "metric"))
                lookup.setdefault(key, {})[model] = row
    differences = defaultdict(list)
    for (dataset, task, fraction, seed, metric), rows in lookup.items():
        if "learned" not in rows:
            continue
        for baseline in ("fixed", "byte"):
            if baseline not in rows:
                continue
            learned, other = rows["learned"], rows[baseline]
            if learned["labels"] != other["labels"]:
                raise ValueError("Inconsistent label budgets across models")
            direction = 1 if metric == "auroc" else -1
            differences[dataset, task, fraction, baseline, metric].append(
                (seed, direction * (learned["test"] - other["test"])))
    return [dict(dataset=dataset, task=task, fraction=fraction, compared_with=baseline, metric=metric,
                 per_seed=dict(values), mean_learned_advantage=float(np.mean([d for _,d in values])))
            for (dataset, task, fraction, baseline, metric), values in sorted(differences.items())]


def figures(report, output):
    models = report["models"]
    properties = sorted({(r["dataset"], r["task"]) for m in models.values() for v in m["readouts"].values()
                         for r in v["probes"] if r["dataset"] != "structure"})
    if not properties:
        return
    def rows(model, level, pair):
        return [r for r in models[model]["readouts"].get(level, {}).get("probes", [])
                if (r["dataset"], r["task"]) == pair and r["head"] == "linear" and r.get("test") is not None]
    def save(fig, name):
        fig.savefig(output / f"{name}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(math.ceil(len(properties)/3), 3, figsize=(11, 3*math.ceil(len(properties)/3)), squeeze=False)
    for ax, pair in zip(axes.flat, properties):
        for model in models:
            points = rows(model, "p128__multiscale_mean", pair)
            fractions = sorted({r["fraction"] for r in points})
            samples = [[r["test"] for r in points if r["fraction"] == f] for f in fractions]
            if samples:
                ax.errorbar(np.array(fractions)*100, [np.mean(x) for x in samples], yerr=[np.std(x) for x in samples],
                            marker="o", label=model)
                ax.set_ylabel(points[0]["metric"].upper())
        ax.set(title=f"{pair[0]} · {pair[1]}", xlabel="% training labels")
        if ax.lines:
            ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(properties):]:
        ax.set_visible(False)
    fig.tight_layout()
    save(fig, "label-efficiency")
    structural = sorted({r["task"] for m in models.values() for v in m["readouts"].values()
                         for r in v["probes"] if r["dataset"] == "structure"})
    levels = [(m, k) for m, v in models.items() for k in v["readouts"] if k.startswith("p128__")]
    if structural and levels:
        values = np.full((len(structural), len(levels)), np.nan)
        raw = values.copy()
        for i, task in enumerate(structural):
            for j, (model, level) in enumerate(levels):
                points = rows(model, level, ("structure", task))
                if points:
                    raw[i, j] = points[0]["test"]
                    values[i, j] = raw[i,j] * (-1 if points[0]["metric"] == "rmse" else 1)
            mask = np.isfinite(values[i])
            if mask.any():
                data = values[i,mask]
                values[i,mask] = (data-data.min())/max(data.max()-data.min(), 1e-12)
        fig, ax = plt.subplots(figsize=(max(11, .65*len(levels)), 6))
        heat = ax.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(levels)), [f"{m}/{k[6:]}" for m,k in levels], rotation=55, ha="right")
        ax.set_yticks(range(len(structural)), structural)
        for i,j in zip(*np.where(np.isfinite(raw))):
            ax.text(j,i,f"{raw[i,j]:.2f}",ha="center",va="center",fontsize=6,color="white" if values[i,j]<.56 else "black")
        fig.colorbar(heat, ax=ax, label="Relative quality within property")
        save(fig, "information-retention")
    fig, ax = plt.subplots(figsize=(8,4))
    values = [(m, d, v) for m, report in models.items() for d, v in
              report["readouts"].get("p128__multiscale_mean", {}).get("geometry", {}).get("views", {}).items()
              if v["between_cosine"] is not None]
    if values:
        labels = [f"{m}/{d}" for m,d,_ in values]
        for i, (_,_,v) in enumerate(values):
            ax.plot([v["between_cosine"],v["within_cosine"]],[i,i],"o-",color="#146aa3")
        ax.set(yticks=range(len(labels)),yticklabels=labels,xlabel="Cosine similarity (between → within)")
    save(fig, "smiles-invariance")
    fig, axes = plt.subplots(math.ceil(len(properties)/3), 3, figsize=(11,3*math.ceil(len(properties)/3)), squeeze=False)
    for ax, pair in zip(axes.flat, properties):
        for model, level in levels:
            # Completed and multiscale readouts use decoded or mixed resolutions.
            if "completed" in level or "multiscale" in level:
                continue
            points = [r["test"] for r in rows(model, level, pair) if r["fraction"] == 1]
            meta = models[model]["metadata"]
            if points:
                retained = meta["captured_positions"].get(level[6:], meta["packed_positions"])
                ax.scatter(meta["packed_positions"]/retained, np.mean(points), s=13)
                if "stage_" in level or level.endswith("decoded_mean") or level.endswith("mean_final"):
                    ax.annotate(f"{model}/{level[6:].split('_mean')[0]}", (meta["packed_positions"]/retained,
                                np.mean(points)), fontsize=5)
        ax.set(title=f"{pair[0]} · {pair[1]}", xlabel="Packed / retained positions",
               ylabel="AUROC" if pair[0] in ("bbbp", "clintox") else "RMSE")
    for ax in list(axes.flat)[len(properties):]:
        ax.set_visible(False)
    fig.tight_layout()
    save(fig, "quality-vs-compression")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.protocol, args.cache, args.output)


if __name__ == "__main__":
    main()
