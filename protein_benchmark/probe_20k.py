"""Frozen 20K checkpoint probes; no encoder training, no test-set access."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from tokenizers import Tokenizer, models, trainers

from protein_benchmark.scale_run import (
    ALPHABET, ARMS, IDS, PAD, YEAST_ALPHABET, ProteinEncoder, load_swissprot, piece_batch, span_mask_batch,
)

CLASSES = ("coil", "helix", "strand")
FIELDS = "accession,sequence,ft_helix,ft_strand,ft_turn,ft_domain,ft_act_site,ft_binding"
FEATURE_TYPES = {"Helix", "Beta strand", "Strand", "Turn", "Domain", "Active site", "Binding site"}
DATA_SHA = "c598223900dea308fa70b509d2e27566a4a6e5128cb6ec02819269f625197ec2"
SEED = 19


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validation_records(cache):
    cache = Path(cache)
    if not cache.is_file():
        raise FileNotFoundError("Pinned training corpus missing; refusing to download a new corpus")
    if hashlib.sha256(cache.read_bytes()).hexdigest() != DATA_SHA:
        raise ValueError("Corpus differs from the completed 20K run")
    groups, metadata = load_swissprot(str(cache))
    validation = groups["validation"]
    if len(validation) != 2498 or metadata["split_counts"]["test"] != 1249:
        raise ValueError("Unexpected pinned split")
    wanted = {accession for accession, _ in validation}
    with cache.open(encoding="utf-8", newline="") as stream:
        rows = {row["accession"]: row for row in csv.DictReader(stream, delimiter="\t")
                if row["accession"] in wanted}
    return [dict(accession=a, sequence=s, group=rows[a]["group"], original=rows[a]["sequence"])
            for a, s in validation]


def fetch_batch(accessions):
    url = "https://rest.uniprot.org/uniprotkb/search?" + urlencode({
        "query": "(" + " OR ".join("accession:" + a for a in accessions) + ")",
        "fields": FIELDS, "format": "json", "size": len(accessions),
    })
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"Accept": "application/json",
                                               "User-Agent": "hnet-protein-probe/1"}), timeout=25) as response:
                if response.headers.get("Link"):
                    raise RuntimeError("Unexpected pagination in accession batch")
                return response.headers.get("X-UniProt-Release"), json.load(response)["results"]
        except (HTTPError, URLError, TimeoutError) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def annotations(records, path, commit=None):
    path = Path(path)
    expected = {r["accession"]: r["original"] for r in records}
    expected_types = sorted(FEATURE_TYPES)
    if path.exists():
        print(f"Reusing annotation cache: {path}", flush=True)
        cached = json.loads(path.read_text())
        if (cached["corpus_sha256"] != DATA_SHA or set(cached["entries"]) != set(expected)
                or cached.get("feature_types") != expected_types):
            raise ValueError("Annotation cache does not match pinned validation accessions or feature schema")
    else:
        accessions = sorted(expected)
        batches = [accessions[i:i + 40] for i in range(0, len(accessions), 40)]
        entries, releases = {}, set()
        with ThreadPoolExecutor(max_workers=5) as pool:
            for batch, (release, results) in zip(batches, pool.map(fetch_batch, batches)):
                releases.add(release)
                for item in results:
                    a = item["primaryAccession"]
                    if a not in batch or a in entries:
                        raise ValueError(f"Unexpected or duplicate annotation accession: {a}")
                    if item["sequence"]["value"] != expected[a]:
                        raise ValueError(f"UniProt sequence changed for {a}; cannot align annotations")
                    entries[a] = dict(sequence_sha256=hashlib.sha256(expected[a].encode()).hexdigest(),
                                      features=[f for f in item.get("features", []) if f["type"] in FEATURE_TYPES])
                if not set(batch) <= entries.keys():
                    raise ValueError("Missing annotation accession(s): " + ", ".join(sorted(set(batch) - entries.keys())))
        if len(releases) != 1:
            raise ValueError("UniProt release changed during annotation fetch")
        cached = dict(corpus_sha256=DATA_SHA, release=next(iter(releases)),
                      feature_types=expected_types, entries=entries)
        atomic_json(path, cached)
        if commit:
            commit()
    for a, sequence in expected.items():
        if cached["entries"][a]["sequence_sha256"] != hashlib.sha256(sequence.encode()).hexdigest():
            raise ValueError(f"Cached sequence mismatch: {a}")
    return cached


def label_features(length, features):
    """UniProt locations are 1-based inclusive; cuts are 0-based starts of next chunk."""
    labels = torch.zeros(length, dtype=torch.long)
    helix = torch.zeros(length, dtype=torch.bool)
    strand = torch.zeros(length, dtype=torch.bool)
    site = torch.zeros(length, dtype=torch.bool)
    domain = set()
    has_ss = has_domain = False
    for f in features:
        loc = f["location"]
        start, end = loc["start"], loc["end"]
        if start.get("modifier", "EXACT") != "EXACT" or end.get("modifier", "EXACT") != "EXACT":
            continue
        a, b = start.get("value"), end.get("value")
        if not isinstance(a, int) or not isinstance(b, int) or not 1 <= a <= b <= length:
            continue
        kind = f["type"]
        if kind in ("Helix", "Beta strand", "Strand"):
            (helix if kind == "Helix" else strand)[a - 1:b] = True
            has_ss = True
        elif kind == "Domain":
            has_domain = True
            domain.update(p for p in (a - 1, b) if 0 < p < length)
        elif kind in ("Active site", "Binding site"):
            site[a - 1:b] = True
    labels[helix] = 1
    labels[strand] = 2
    conflict = helix & strand
    labels[conflict] = -1  # omit contradictory evidence, rather than inventing a class
    has_ss = bool((labels > 0).any())
    transitions = ((labels[1:] != labels[:-1]) & (labels[1:] >= 0) & (labels[:-1] >= 0)).nonzero().flatten().add(1).tolist()
    return dict(labels=labels, site=site, domain=sorted(domain), transitions=transitions,
                has_ss=has_ss, has_domain=has_domain)


def annotated_records(records, entries):
    result = []
    for r in records:
        annotation = label_features(len(r["sequence"]), entries[r["accession"]]["features"])
        result.append(dict(r, **annotation))
    return result


def group_class_counts(records):
    groups = defaultdict(list)
    counts = defaultdict(lambda: [0, 0, 0])
    for r in records:
        if not r["has_ss"]:
            continue
        key = r["group"]
        groups[key].append(r["accession"])
        valid = r["labels"][r["labels"] >= 0]
        counts[key] = [a + b for a, b in zip(counts[key], torch.bincount(valid, minlength=3).tolist())]
    return groups, counts


def annotation_diagnostics(records):
    groups, counts = group_class_counts(records)
    totals = [sum(c[i] for c in counts.values()) for i in range(3)]
    support = [sum(c[i] > 0 for c in counts.values()) for i in range(3)]
    return dict(validation_proteins=len(records),
                annotated_proteins=sum(r["has_ss"] or r["has_domain"] for r in records),
                ss_proteins=sum(r["has_ss"] for r in records),
                domain_proteins=sum(r["has_domain"] for r in records),
                active_binding_proteins=sum(bool(r["site"].any()) for r in records),
                conflicting_ss_residues=sum(int((r["labels"] < 0).sum()) for r in records),
                per_class_residue_counts=dict(zip(CLASSES, totals)),
                per_class_group_counts=dict(zip(CLASSES, support)),
                ss_primary_groups=len(groups))


def probe_split(records):
    """Find a deterministic group-disjoint split with all classes in both partitions."""
    groups, counts = group_class_counts(records)
    keys = sorted(groups)
    total = [sum(counts[k][i] for k in keys) for i in range(3)]
    support = [sum(counts[k][i] > 0 for k in keys) for i in range(3)]
    missing = [f"{name}: {n} groups" for name, n in zip(CLASSES, support) if n < 2]
    if missing:
        return None, None, "Insufficient group support: " + ", ".join(missing)
    n_proteins = sum(map(len, groups.values()))
    best = None
    def consider(selected, n, c):
        nonlocal best
        if not all(0 < c[i] < total[i] for i in range(3)):
            return
        # Integer distance to 20%, then lexicographic group IDs.
        distance = abs(5 * n - n_proteins)
        if best is None or distance <= best[0]:
            candidate = (distance, tuple(sorted(selected)))
            if best is None or candidate < best:
                best = candidate

    # Exact feasibility witness: any valid eval set contains a cover of <=3
    # groups (one per class), and removing other groups preserves train coverage.
    # Only up to 7 distinct nonzero class-presence masks exist. At most two
    # representatives per mask suffice: selecting duplicates never adds coverage.
    from itertools import combinations
    by_mask = defaultdict(list)
    for k in keys:
        by_mask[tuple(v > 0 for v in counts[k])].append(k)
    representatives = [min(ks, key=lambda k: (len(groups[k]), k)) for ks in by_mask.values()]
    for size in (1, 2, 3):
        for selected in combinations(sorted(representatives), size):
            c = [sum(counts[k][i] for k in selected) for i in range(3)]
            n = sum(len(groups[k]) for k in selected)
            consider(selected, n, c)
    if best is None:
        return None, None, "No group-disjoint partition covers all three classes on both sides"

    witness = best[1]
    rng = random.Random(SEED)
    for _ in range(500):
        order = keys.copy()
        rng.shuffle(order)
        # Evaluate all prefixes; also grow a valid witness toward 20%.
        for prefix in ((), witness):
            selected = list(prefix)
            used = set(prefix)
            c = [sum(counts[k][i] for k in prefix) for i in range(3)]
            n = sum(len(groups[k]) for k in prefix)
            for k in order:
                if k in used:
                    continue
                next_c = [a + b for a, b in zip(c, counts[k])]
                if any(next_c[i] >= total[i] for i in range(3)):
                    if prefix:
                        continue
                    break
                selected.append(k)
                c = next_c
                n += len(groups[k])
                consider(selected, n, c)
                if prefix and 5 * n >= n_proteins:
                    break
    eval_ids = {a for k in best[1] for a in groups[k]}
    train_ids = {a for ids in groups.values() for a in ids} - eval_ids
    return train_ids, eval_ids, None


def statistical_baselines(train_records, val_records, mask_seed=173, prior_strength=30.0):
    """Decompose masked-span validation BPR into corpus unigram, edge n-grams, and per-protein composition."""
    n_alpha = len(ALPHABET)
    unigram_counts = [1.0] * n_alpha
    left_bigram = [[0.0] * n_alpha for _ in range(n_alpha)]
    right_bigram = [[0.0] * n_alpha for _ in range(n_alpha)]
    for _, seq in train_records:
        ids = [IDS[c] for c in seq]
        for idx in ids:
            unigram_counts[idx] += 1.0
        for a, b in zip(ids, ids[1:]):
            left_bigram[a][b] += 1.0
            right_bigram[b][a] += 1.0
    total_uni = sum(unigram_counts)
    p_uni = [c / total_uni for c in unigram_counts]

    def smooth_row(row, alpha=20.0):
        s = sum(row) + alpha
        return [(row[i] + alpha * p_uni[i]) / s for i in range(n_alpha)]

    p_left = [smooth_row(row) for row in left_bigram]
    p_right = [smooth_row(row) for row in right_bigram]

    masked_inputs, targets = span_mask_batch(val_records, mask_seed)
    uni_bits = edge_bits = comp_bits = combined_bits = 0.0
    scored = edge_positions = 0
    for masked, target_row in zip(masked_inputs, targets):
        length = len(masked)
        vis_counts = [0.0] * n_alpha
        for ch in masked:
            if ch != "?":
                vis_counts[IDS[ch]] += 1.0
        vis_total = sum(vis_counts)
        denom = vis_total + prior_strength
        p_comp = [(vis_counts[i] + prior_strength * p_uni[i]) / denom for i in range(n_alpha)]
        for pos in range(length):
            y = int(target_row[pos].item())
            if y == -100:
                continue
            scored += 1
            uni_bits += -math.log2(p_uni[y])
            comp_bits += -math.log2(p_comp[y])
            left_vis = masked[pos - 1] if pos > 0 and masked[pos - 1] != "?" else None
            right_vis = masked[pos + 1] if pos + 1 < length and masked[pos + 1] != "?" else None
            if left_vis is not None and right_vis is not None:
                edge_positions += 1
                p_edge = 0.5 * (p_left[IDS[left_vis]][y] + p_right[IDS[right_vis]][y])
            elif left_vis is not None:
                edge_positions += 1
                p_edge = p_left[IDS[left_vis]][y]
            elif right_vis is not None:
                edge_positions += 1
                p_edge = p_right[IDS[right_vis]][y]
            else:
                p_edge = p_uni[y]
            edge_bits += -math.log2(p_edge)
            # Combine per-protein composition with flanking bigram ratio (clipped to valid prob via renormalized blend).
            if left_vis is not None or right_vis is not None:
                p_l = p_left[IDS[left_vis]] if left_vis is not None else None
                p_r = p_right[IDS[right_vis]] if right_vis is not None else None
                unnorm = []
                for k in range(n_alpha):
                    ratio = 1.0
                    if p_l is not None:
                        ratio *= p_l[k] / p_uni[k]
                    if p_r is not None:
                        ratio *= p_r[k] / p_uni[k]
                    unnorm.append(p_comp[k] * ratio)
                z = sum(unnorm)
                p_comb = unnorm[y] / z
            else:
                p_comb = p_comp[y]
            combined_bits += -math.log2(p_comb)
    return dict(
        scored_residues=scored,
        edge_residues=edge_positions,
        edge_fraction=edge_positions / scored if scored else 0.0,
        prior_strength=prior_strength,
        corpus_unigram_bpr=uni_bits / scored,
        corpus_edge_bigram_bpr=edge_bits / scored,
        protein_composition_bpr=comp_bits / scored,
        composition_plus_edge_bigram_bpr=combined_bits / scored,
    )


@torch.no_grad()
def extract(model, records, arm, tokenizer, device, batch_size=16):
    model.eval()
    model.requires_grad_(False)
    features_no_skip, features_with_skip, sizes = {}, {}, {}
    captures = []
    hook = model.decoder.register_forward_hook(lambda module, args, output: captures.append(output))
    try:
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            seq = [r["sequence"] for r in batch]
            lengths = list(map(len, seq))
            tokens = pad_sequence([torch.tensor([IDS[c] for c in s]) for s in seq],
                                  batch_first=True, padding_value=PAD).to(device)
            pieces = piece_batch(tokenizer, seq) if arm == "bpe" else None
            captures.clear()
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                _, _, spans = model(tokens, lengths, arm, pieces)
            # Decoder invocation 0 is decoded_no_skip; invocation 1 includes the local skip.
            assert len(captures) == 2 and captures[0].shape == (*tokens.shape, 256)
            assert captures[1].shape == (*tokens.shape, 256)
            for j, r in enumerate(batch):
                a, length = r["accession"], lengths[j]
                sizes[a] = spans[j].cpu().tolist()
                assert sum(sizes[a]) == length and min(sizes[a]) > 0
                if r["has_ss"]:
                    features_no_skip[a] = captures[0][j, :length].detach().to("cpu", torch.float16)
                    features_with_skip[a] = captures[1][j, :length].detach().to("cpu", torch.float16)
    finally:
        hook.remove()
    return features_no_skip, features_with_skip, sizes


def matched_boundaries(pred, truth, tolerance=2):
    """Maximum-cardinality one-to-one matching of sorted cuts within tolerance."""
    i = j = tp = 0
    while i < len(pred) and j < len(truth):
        if pred[i] < truth[j] - tolerance:
            i += 1
        elif truth[j] < pred[i] - tolerance:
            j += 1
        else:
            tp += 1
            i += 1
            j += 1
    return tp, len(pred), len(truth)


def boundary_scores(counts):
    tp, predicted, true = counts
    precision = tp / predicted if predicted else None
    recall = tp / true if true else None
    f1 = 2 * tp / (predicted + true) if true else None
    return dict(tp=tp, predicted=predicted, annotated=true, precision=precision, recall=recall, f1=f1)


def audit(records, chunks, repeats=1):
    # Residue-weighted chunk length, not chunk-weighted; active/binding sites can overlap SS.
    lengths = {k: [] for k in (*CLASSES, "active_binding")}
    counts = {k: [0, 0, 0] for k in ("secondary_structure", "domain")}
    proteins = {k: 0 for k in counts}
    for r in records:
        a = r["accession"]
        for spans in chunks[a]:
            cuts = torch.tensor(spans).cumsum(0)[:-1].tolist()
            per_residue = torch.repeat_interleave(torch.tensor(spans), torch.tensor(spans))
            if r["has_ss"]:
                for k, name in enumerate(CLASSES):
                    lengths[name].append(per_residue[r["labels"] == k])
            lengths["active_binding"].append(per_residue[r["site"]])
            for name, truth, eligible in (
                ("secondary_structure", r["transitions"], r["has_ss"]),
                ("domain", r["domain"], r["has_domain"]),
            ):
                if eligible:
                    proteins[name] += 1
                    counts[name] = [x + y for x, y in zip(counts[name], matched_boundaries(cuts, truth))]
    summary = {}
    for name, values in lengths.items():
        v = torch.cat(values).float() if values else torch.empty(0)
        summary[name] = dict(residues=int(v.numel() / repeats), mean=v.mean().item() if v.numel() else None,
                             median=v.quantile(.5).item() if v.numel() else None)
    return dict(chunk_lengths=summary, boundaries={name: dict(**boundary_scores(c),
                proteins=proteins[name] // repeats) for name, c in counts.items()}, repeats=repeats)


def random_chunks(records, adaptive, repeats=10):
    rng = random.Random(SEED)
    result = {}
    for r in records:
        a, length = r["accession"], len(r["sequence"])
        result[a] = []
        for _ in range(repeats):
            cuts = [0, *sorted(rng.sample(range(1, length), len(adaptive[a]) - 1)), length]
            result[a].append([b - a for a, b in zip(cuts, cuts[1:])])
    return result


def linear_probe(records, features, train_ids, eval_ids, device, epochs=15):
    def stack(ids):
        rows = [r for r in records if r["accession"] in ids]
        x = torch.cat([features[r["accession"]] for r in rows])
        y = torch.cat([r["labels"] for r in rows])
        valid = y >= 0
        return x[valid].to(device), y[valid].to(device)
    x, y = stack(train_ids)
    vx, vy = stack(eval_ids)
    if not all(torch.bincount(t, minlength=3).min().item() > 0 for t in (y, vy)):
        raise ValueError("Probe split lacks a secondary-structure class")
    torch.manual_seed(SEED)
    head = nn.Linear(256, 3).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=.01)
    rng = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        head.train()
        for idx in torch.randperm(len(y), generator=rng).split(4096):
            idx = idx.to(device)
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(head(x[idx].float()), y[idx]).backward()
            opt.step()
    confusion = torch.zeros(9, dtype=torch.long, device=device)
    head.eval()
    with torch.no_grad():
        for batch, truth in zip(vx.split(4096), vy.split(4096)):
            pred = head(batch.float()).argmax(-1)
            confusion += torch.bincount(truth * 3 + pred, minlength=9)
    c = confusion.reshape(3, 3).cpu()
    tp = c.diag().float()
    f1 = 2 * tp / (c.sum(0) + c.sum(1)).clamp_min(1)
    acc = tp / c.sum(1).clamp_min(1)
    return dict(macro_f1=f1.mean().item(), per_class_accuracy=dict(zip(CLASSES, acc.tolist())),
                per_class_f1=dict(zip(CLASSES, f1.tolist())), confusion=c.tolist(),
                train_residues=len(y), eval_residues=len(vy),
                train_class_counts=torch.bincount(y, minlength=3).cpu().tolist(),
                eval_class_counts=c.sum(1).tolist())


def run_probes(records, checkpoint_dir, device, epochs=15):
    diagnostics = annotation_diagnostics(records)
    print("Annotation diagnostics: " + json.dumps(diagnostics, sort_keys=True), flush=True)
    train_ids, eval_ids, reason = probe_split(records)
    feasible = reason is None
    group = {r["accession"]: r["group"] for r in records}
    split = None
    if feasible:
        assert not ({group[a] for a in train_ids} & {group[a] for a in eval_ids})
        def class_counts(ids):
            return dict(zip(CLASSES, [sum(int((r["labels"] == i).sum()) for r in records
                                         if r["accession"] in ids) for i in range(3)]))
        split = dict(train=sorted(train_ids), eval=sorted(eval_ids),
                     train_groups=len({group[a] for a in train_ids}),
                     eval_groups=len({group[a] for a in eval_ids}),
                     eval_fraction=len(eval_ids) / (len(train_ids) + len(eval_ids)),
                     train_class_counts=class_counts(train_ids), eval_class_counts=class_counts(eval_ids))
        print("Probe B split: " + json.dumps({k: v for k, v in split.items() if k not in ("train", "eval")}), flush=True)
    else:
        print("Probe B infeasible: " + reason, flush=True)
    eligible = [r for r in records if r["has_ss"] or r["has_domain"]]
    root = Path(checkpoint_dir)
    probe_a, probe_b, probe_b_with_skip = {}, {}, {}
    # Complete A independently, before any linear classifier or BPE load.
    for arm in ("fixed", "adaptive"):
        model = ProteinEncoder(4096).to(device)
        path = root / f"swissprot-25k-{arm}-seed19-update20000.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        features_ns, features_ws, sizes = extract(model, eligible, arm, None, device)
        del model, features_ns, features_ws
        probe_a[arm] = audit(eligible, {a: [s] for a, s in sizes.items()})
        if arm == "adaptive":
            probe_a["random"] = audit(eligible, random_chunks(eligible, sizes), repeats=10)
    print("Probe A completed", flush=True)
    if feasible:
        tokenizer = Tokenizer.from_file(str(root / "swissprot-25k-bpe-seed19.tokenizer.json"))
        ss_records = [r for r in eligible if r["has_ss"]]
        for arm in ARMS:
            start = time.perf_counter()
            model = ProteinEncoder(4096).to(device)
            path = root / f"swissprot-25k-{arm}-seed19-update20000.pt"
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            features_ns, features_ws, _ = extract(model, ss_records, arm, tokenizer, device)
            del model
            probe_b[arm] = linear_probe(ss_records, features_ns, train_ids, eval_ids, device, epochs=epochs)
            probe_b[arm]["checkpoint"] = str(path)
            probe_b[arm]["seconds"] = time.perf_counter() - start
            start_ws = time.perf_counter()
            probe_b_with_skip[arm] = linear_probe(ss_records, features_ws, train_ids, eval_ids, device, epochs=epochs)
            probe_b_with_skip[arm]["checkpoint"] = str(path)
            probe_b_with_skip[arm]["seconds"] = time.perf_counter() - start_ws
            del features_ns, features_ws
            print(f"Frozen {arm}: no_skip macro-F1={probe_b[arm]['macro_f1']:.5f} | "
                  f"with_skip macro-F1={probe_b_with_skip[arm]['macro_f1']:.5f}", flush=True)
    return dict(seed=SEED, **{k: diagnostics[k] for k in ("annotated_proteins", "ss_proteins", "domain_proteins", "conflicting_ss_residues")},
                annotation_diagnostics=diagnostics, split=split,
                probe_b_status="completed" if feasible else "infeasible", probe_b_reason=reason,
                settings=dict(encoder_frozen=True, representation="decoded_no_skip and decoded_with_skip before decoder_norm",
                              unmasked=True, epochs=epochs, lr=.001, batch_residues=4096,
                              secondary_structure="coil/other includes unannotated residues of SS-annotated proteins; conflicting labels excluded; Beta strand mapped to strand",
                              group="pinned primary Pfam, family or accession fallback",
                              boundary_tolerance=2, boundary_matching="one-to-one micro",
                              random_repeats=10, chunk_length="residue-weighted"),
                probe_a=probe_a, probe_b=probe_b, probe_b_with_skip=probe_b_with_skip)


def print_summary(result):
    def fmt(v):
        return "—" if v is None else f"{v:.4f}"
    print("| Routing | Coil mean/median | Helix mean/median | Strand mean/median | Site mean/median | SS F1 / recall | Domain F1 / recall |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for arm, row in result["probe_a"].items():
        lengths = [" / ".join(fmt(row["chunk_lengths"][k][m]) for m in ("mean", "median"))
                   for k in (*CLASSES, "active_binding")]
        boundaries = [" / ".join(fmt(row["boundaries"][k][m]) for m in ("f1", "recall"))
                      for k in ("secondary_structure", "domain")]
        print("| " + " | ".join([arm, *lengths, *boundaries]) + " |")
    if result["probe_b_status"] == "infeasible":
        print("Probe B infeasible: " + result["probe_b_reason"])
        return
    print("\n| Arm | Macro-F1 | Coil acc | Helix acc | Strand acc |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for arm, row in result["probe_b"].items():
        print("| " + " | ".join([arm, fmt(row["macro_f1"]),
                                *[fmt(row["per_class_accuracy"][k]) for k in CLASSES]]) + " |")


def preflight():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    records, entries = [], {}
    def feature(kind, a, b):
        return dict(type=kind, location=dict(start=dict(value=a), end=dict(value=b)))
    for i in range(10):
        a = f"synthetic-{i}"
        sequence = "".join(rng.choices(ALPHABET, k=40 + i))
        records.append(dict(accession=a, sequence=sequence, group=f"pfam:{i // 2}"))
        features = [feature("Helix", 3, 10), feature("Beta strand", 16, 21),
                    feature("Domain", 5, 28), feature("Active site", 17, 17)]
        if i == 9:
            features = [feature("Domain", 5, 28)]
        entries[a] = dict(features=features)
    annotated = annotated_records(records, entries)
    assert annotated[0]["transitions"] == [2, 10, 15, 21]
    assert annotated[0]["domain"] == [4, 28] and annotated[0]["site"].sum() == 1
    assert matched_boundaries([1, 2, 10], [2, 12]) == (2, 3, 2)
    assert not annotated[-1]["has_ss"] and annotated[-1]["has_domain"]
    pairs = [(r["accession"], r["sequence"]) for r in records]
    stats = statistical_baselines(pairs[:6], pairs[6:])
    assert all(math.isfinite(stats[k]) and stats[k] > 0 for k in (
        "corpus_unigram_bpr", "corpus_edge_bigram_bpr", "protein_composition_bpr", "composition_plus_edge_bigram_bpr"))
    def rare_case(strand_groups):
        return [dict(r, group=f"pfam:rare-{i}", **label_features(len(r["sequence"]),
                     [feature("Helix", 3, 10), feature("Domain", 5, 28)] +
                     ([feature("Beta strand", 16, 21)] if i < strand_groups else [])))
                for i, r in enumerate(records)]
    rare = rare_case(2)
    train, eval_ids, reason = probe_split(rare)
    assert reason is None and (train, eval_ids, reason) == probe_split(rare)
    assert not (train & eval_ids) and len(eval_ids) == 2
    for ids in (train, eval_ids):
        assert all(any(bool((r["labels"] == i).any()) for r in rare if r["accession"] in ids)
                   for i in range(3))
    infeasible = rare_case(1)
    train, eval_ids, reason = probe_split(infeasible)
    assert train is None and eval_ids is None and "strand" in reason
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.train_from_iterator((r["sequence"] for r in records),
            trainers.BpeTrainer(vocab_size=64, initial_alphabet=list(ALPHABET), special_tokens=["[UNK]", "?"]))
        tokenizer.save(str(root / "swissprot-25k-bpe-seed19.tokenizer.json"))
        for arm in ARMS:
            torch.save(ProteinEncoder(4096).state_dict(), root / f"swissprot-25k-{arm}-seed19-update20000.pt")
        result = run_probes(annotated, root, "cpu", epochs=15)
        assert set(result["probe_b"]) == set(ARMS)
        assert set(result["probe_b_with_skip"]) == set(ARMS)
        assert set(result["probe_a"]) == {"adaptive", "fixed", "random"}
        assert all(0 <= r["macro_f1"] <= 1 for r in result["probe_b"].values())
        assert all(0 <= r["macro_f1"] <= 1 for r in result["probe_b_with_skip"].values())
        assert "synthetic-9" not in result["split"]["train"] + result["split"]["eval"]
        atomic_json(root / "result.json", result)
        print_summary(result)
        partial = run_probes(infeasible, root, "cpu", epochs=15)
        assert partial["probe_b_status"] == "infeasible" and not partial["probe_b"]
        assert set(partial["probe_a"]) == {"adaptive", "fixed", "random"}
        assert partial["annotation_diagnostics"]["per_class_group_counts"]["strand"] == 1
        atomic_json(root / "infeasible.json", partial)
        print_summary(partial)
    print("Synthetic CPU preflight passed (all four checkpoint loads, both probes).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.parse_args()
    preflight()
