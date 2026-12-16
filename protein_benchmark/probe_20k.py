"""Frozen 20K checkpoint probes; no encoder training, no test-set access."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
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
    ALPHABET, ARMS, IDS, PAD, YEAST_ALPHABET, ProteinEncoder, load_swissprot, piece_batch,
)

CLASSES = ("coil", "helix", "strand")
FIELDS = "accession,sequence,ft_helix,ft_strand,ft_turn,ft_domain,ft_act_site,ft_binding"
FEATURE_TYPES = {"Helix", "Strand", "Turn", "Domain", "Active site", "Binding site"}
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
    if path.exists():
        cached = json.loads(path.read_text())
        if cached["corpus_sha256"] != DATA_SHA or set(cached["entries"]) != set(expected):
            raise ValueError("Annotation cache does not match pinned validation accessions")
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
        cached = dict(corpus_sha256=DATA_SHA, release=next(iter(releases)), entries=entries)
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
        if kind in ("Helix", "Strand"):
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
        if annotation["has_ss"] or annotation["has_domain"]:
            result.append(dict(r, **annotation))
    return result


def probe_split(records):
    # Domain-only entries are eligible for A, but do not supply secondary-structure labels for B.
    eligible = [r for r in records if r["has_ss"]]
    groups = defaultdict(list)
    for r in eligible:
        groups[r["group"]].append(r["accession"])
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    if len(keys) < 2:
        raise ValueError("Need at least two disjoint annotation groups")
    target = .2 * len(eligible)
    n = min(range(1, len(keys)), key=lambda i: abs(sum(len(groups[k]) for k in keys[:i]) - target))
    eval_ids = {a for k in keys[:n] for a in groups[k]}
    train_ids = {r["accession"] for r in eligible} - eval_ids
    return train_ids, eval_ids


@torch.no_grad()
def extract(model, records, arm, tokenizer, device, batch_size=16):
    model.eval()
    model.requires_grad_(False)
    features, sizes = {}, {}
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
            for j, r in enumerate(batch):
                a, length = r["accession"], lengths[j]
                sizes[a] = spans[j].cpu().tolist()
                assert sum(sizes[a]) == length and min(sizes[a]) > 0
                if r["has_ss"]:
                    features[a] = captures[0][j, :length].detach().to("cpu", torch.float16)
    finally:
        hook.remove()
    return features, sizes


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
    train_ids, eval_ids = probe_split(records)
    group = {r["accession"]: r["group"] for r in records}
    assert not ({group[a] for a in train_ids} & {group[a] for a in eval_ids})
    root = Path(checkpoint_dir)
    tokenizer = Tokenizer.from_file(str(root / "swissprot-25k-bpe-seed19.tokenizer.json"))
    probe_a, probe_b = {}, {}
    for arm in ARMS:
        start = time.perf_counter()
        model = ProteinEncoder(4096).to(device)
        path = root / f"swissprot-25k-{arm}-seed19-update20000.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        features, sizes = extract(model, records, arm, tokenizer, device)
        del model
        if arm in ("adaptive", "fixed"):
            probe_a[arm] = audit(records, {a: [s] for a, s in sizes.items()})
            if arm == "adaptive":
                probe_a["random"] = audit(records, random_chunks(records, sizes), repeats=10)
        probe_b[arm] = linear_probe(records, features, train_ids, eval_ids, device, epochs=epochs)
        probe_b[arm]["checkpoint"] = str(path)
        probe_b[arm]["seconds"] = time.perf_counter() - start
        del features
        print(f"Frozen {arm}: macro-F1={probe_b[arm]['macro_f1']:.5f}", flush=True)
    return dict(seed=SEED, annotated_proteins=len(records), ss_proteins=sum(r["has_ss"] for r in records),
                domain_proteins=sum(r["has_domain"] for r in records),
                conflicting_ss_residues=sum(int((r["labels"] < 0).sum()) for r in records),
                split=dict(train=sorted(train_ids), eval=sorted(eval_ids),
                           train_groups=len({group[a] for a in train_ids}),
                           eval_groups=len({group[a] for a in eval_ids})),
                settings=dict(encoder_frozen=True, representation="decoded_no_skip before decoder_norm",
                              unmasked=True, epochs=epochs, lr=.001, batch_residues=4096,
                              secondary_structure="coil/other includes unannotated residues of SS-annotated proteins; conflicting labels excluded",
                              group="pinned primary Pfam, family or accession fallback",
                              boundary_tolerance=2, boundary_matching="one-to-one micro",
                              random_repeats=10, chunk_length="residue-weighted"),
                probe_a=probe_a, probe_b=probe_b)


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
        features = [feature("Helix", 3, 10), feature("Strand", 16, 21),
                    feature("Domain", 5, 28), feature("Active site", 17, 17)]
        if i == 9:
            features = [feature("Domain", 5, 28)]
        entries[a] = dict(features=features)
    annotated = annotated_records(records, entries)
    assert annotated[0]["transitions"] == [2, 10, 15, 21]
    assert annotated[0]["domain"] == [4, 28] and annotated[0]["site"].sum() == 1
    assert matched_boundaries([1, 2, 10], [2, 12]) == (2, 3, 2)
    assert not annotated[-1]["has_ss"] and annotated[-1]["has_domain"]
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
        assert set(result["probe_a"]) == {"adaptive", "fixed", "random"}
        assert all(0 <= r["macro_f1"] <= 1 for r in result["probe_b"].values())
        assert "synthetic-9" not in result["split"]["train"] + result["split"]["eval"]
        atomic_json(root / "result.json", result)
        print_summary(result)
    print("Synthetic CPU preflight passed (all four checkpoint loads, both probes).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.parse_args()
    preflight()
