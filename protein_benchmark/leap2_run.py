"""Leap 2: Training-only structure-guided protein H-Net, strict multi-tolerance boundary audit,
zero-shot ProteinGym DMS mutation sensitivity, and 1-AA mutation boundary stability.

Inference stays 100% sequence-only across all arms; test split remains strictly reserved.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import tempfile
import time
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from tokenizers import Tokenizer, models, trainers

from protein_benchmark.leap1_run import (
    Leap1ProteinEncoder,
    evaluate_leap1,
    extract_leap1_probe,
    make_batch,
)
from protein_benchmark.probe_20k import (
    CLASSES,
    DATA_SHA,
    FEATURE_TYPES,
    annotated_records,
    audit,
    boundary_scores,
    fetch_batch,
    label_features,
    linear_probe,
    matched_boundaries,
    probe_split,
    random_chunks,
)
from protein_benchmark.scale_run import (
    ALPHABET,
    IDS,
    MASK,
    PAD,
    YEAST_ALPHABET,
    ProteinEncoder,
    masked_bits,
    piece_batch,
    span_mask_batch,
)

LEAP2_TRAIN_ARMS = ("adaptive_unsupervised", "adaptive_struct_guided")
AA_TO_ALPHA = str.maketrans(YEAST_ALPHABET, ALPHABET)


def _fetch_json_polite(url, max_attempts=6):
    for attempt in range(max_attempts):
        try:
            with urlopen(Request(url, headers={"Accept": "application/json",
                                               "User-Agent": "hnet-protein-leap2/1"}), timeout=45) as resp:
                release = resp.headers.get("X-UniProt-Release")
                link = resp.headers.get("Link", "")
                data = json.load(resp)
                return release, link, data
        except (HTTPError, URLError, TimeoutError) as exc:
            code = exc.code if isinstance(exc, HTTPError) else None
            if code is not None and code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {code} fetching {url[:120]}") from None
            if attempt == max_attempts - 1:
                raise RuntimeError(f"Failed after {max_attempts} attempts ({exc}) for {url[:120]}") from None
            wait = min(30.0, 2.0 ** (attempt + 1))
            print(f"  UniProt retry {attempt + 1}/{max_attempts} after {wait:.0f}s ({exc})", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def compact_train_annotations(train_pairs, cache_path, commit=None):
    """Fetch and cache compact training-only SS/domain/site indices from UniProt (never touches val/test).

    Uses sequential paginated search (size=500, ~55 requests instead of 426 parallel OR-queries)
    to avoid UniProt HTTP 429 rate limits, then fills any remaining accessions politely.
    """
    path = Path(cache_path)
    expected = {acc: seq.translate(str.maketrans(ALPHABET, YEAST_ALPHABET)) for acc, seq in train_pairs}
    schema_key = sorted(FEATURE_TYPES)
    if path.exists():
        print(f"Reusing compact train annotation cache: {path}", flush=True)
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("corpus_sha256") == DATA_SHA and cached.get("feature_types") == schema_key:
            return cached

    compact = {}
    releases = set()
    t0 = perf_counter()
    fields = "accession,sequence,ft_helix,ft_strand,ft_turn,ft_domain,ft_act_site,ft_binding"
    url = "https://rest.uniprot.org/uniprotkb/search?" + urlencode({
        "query": "reviewed:true AND length:[256 TO 1024]",
        "fields": fields,
        "format": "json",
        "size": 500,
    })
    print(f"Streaming UniProt training annotations for {len(expected)} proteins (size=500 pages)...", flush=True)
    pages = 0
    while url and len(compact) < len(expected) and pages < 65:
        release, link, payload = _fetch_json_polite(url)
        releases.add(release)
        pages += 1
        for item in payload.get("results", []):
            a = item["primaryAccession"]
            if a not in expected or a in compact:
                continue
            if item["sequence"]["value"] != expected[a]:
                continue
            feats = [f for f in item.get("features", []) if f["type"] in FEATURE_TYPES]
            lab = label_features(len(expected[a]), feats)
            sites = lab["site"].nonzero().flatten().tolist()
            compact[a] = dict(
                transitions=lab["transitions"],
                domain=lab["domain"],
                sites=sites,
                has_ss=lab["has_ss"],
                has_domain=lab["has_domain"],
            )
        if pages % 10 == 0 or len(compact) == len(expected):
            print(f"  page {pages}: matched {len(compact)}/{len(expected)} train proteins in {perf_counter() - t0:.1f}s", flush=True)
        nxt = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = nxt.group(1) if nxt else None
        time.sleep(0.15)

    missing = sorted(set(expected) - set(compact))
    if missing:
        print(f"Fetching {len(missing)} remaining train accessions politely in batches of 40...", flush=True)
        for off in range(0, len(missing), 40):
            batch = missing[off:off + 40]
            b_url = "https://rest.uniprot.org/uniprotkb/search?" + urlencode({
                "query": "(" + " OR ".join("accession:" + a for a in batch) + ")",
                "fields": fields,
                "format": "json",
                "size": len(batch),
            })
            release, _, payload = _fetch_json_polite(b_url)
            releases.add(release)
            for item in payload.get("results", []):
                a = item["primaryAccession"]
                if a not in expected or a in compact:
                    continue
                if item["sequence"]["value"] != expected[a]:
                    continue
                feats = [f for f in item.get("features", []) if f["type"] in FEATURE_TYPES]
                lab = label_features(len(expected[a]), feats)
                sites = lab["site"].nonzero().flatten().tolist()
                compact[a] = dict(
                    transitions=lab["transitions"],
                    domain=lab["domain"],
                    sites=sites,
                    has_ss=lab["has_ss"],
                    has_domain=lab["has_domain"],
                )
            time.sleep(0.25)

    cached = dict(
        corpus_sha256=DATA_SHA,
        release=next(iter(releases)) if len(releases) == 1 else ",".join(sorted(filter(None, releases))),
        feature_types=schema_key,
        annotated_count=sum(1 for v in compact.values() if v["has_ss"] or v["has_domain"]),
        ss_count=sum(1 for v in compact.values() if v["has_ss"]),
        entries=compact,
    )
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cached, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)
    if commit is not None:
        commit()
    print(f"Cached compact train annotations: {len(compact)}/{len(expected)} proteins, "
          f"{cached['annotated_count']} annotated ({cached['ss_count']} SS) in {perf_counter() - t0:.1f}s", flush=True)
    return cached


def structural_boundary_loss(router_logits, batch_records, lengths, train_entries, device):
    """Training-only auxiliary BCE pushing router logits to fire at UniProt SS/domain transitions."""
    bsz, seqlen = router_logits.shape
    targets = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
    mask = torch.zeros((bsz, seqlen), device=device, dtype=torch.bool)
    for row, ((acc, _), length) in enumerate(zip(batch_records, lengths)):
        info = train_entries.get(acc)
        if not info or not (info["has_ss"] or info["has_domain"]):
            continue
        mask[row, 1:length] = True
        for pos in info["transitions"]:
            if 1 <= pos < length:
                targets[row, pos] = 1.0
        for pos in info["domain"]:
            if 1 <= pos < length:
                targets[row, pos] = 1.0
        # Gently encourage finer resolution around active/binding sites (start & end of site).
        for pos in info.get("sites", ()):
            if 1 <= pos < length:
                targets[row, pos] = 1.0
    if not mask.any():
        return router_logits.new_zeros(())
    logits_m = router_logits[mask].float()
    targets_m = targets[mask]
    # Positive weight ~3.0 balances sparse ~10-15% structural transitions without collapsing global 5x ratio.
    return F.binary_cross_entropy_with_logits(
        logits_m, targets_m, pos_weight=torch.tensor(3.0, device=device)
    )


def audit_multi_tolerance(records, chunks, tolerances=(0, 1, 2), repeats=1):
    """Evaluate Probe A boundaries at strict tol=0, tol=1, and tol=2 alongside chunk lengths."""
    base = audit(records, chunks, repeats=repeats)
    by_tol = {}
    for tol in tolerances:
        counts = {"secondary_structure": [0, 0, 0], "domain": [0, 0, 0]}
        for r in records:
            a = r["accession"]
            for spans in chunks[a]:
                cuts = torch.tensor(spans).cumsum(0)[:-1].tolist()
                for name, truth, eligible in (
                    ("secondary_structure", r["transitions"], r["has_ss"]),
                    ("domain", r["domain"], r["has_domain"]),
                ):
                    if eligible:
                        counts[name] = [x + y for x, y in zip(counts[name], matched_boundaries(cuts, truth, tolerance=tol))]
        by_tol[f"tol_{tol}"] = {name: boundary_scores(c) for name, c in counts.items()}
    base["boundaries_by_tolerance"] = by_tol
    return base


def _spearman_corr(xs, ys):
    """Exact rank Spearman correlation with average-rank tie handling (zero scipy dependency)."""
    n = len(xs)
    if n < 3:
        return None

    def ranks(vals):
        order = sorted(range(n), key=lambda i: vals[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def fetch_proteingym_assays(cache_path, train_sequences_aa, max_assays=8, commit=None):
    """Download & cache up to `max_assays` decontaminated ProteinGym single-substitution assays (256-1024 aa)."""
    path = Path(cache_path)
    if path.exists():
        print(f"Reusing ProteinGym cache: {path}", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))

    ref_url = "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/reference_files/DMS_substitutions.csv"
    hf_tree_url = "https://huggingface.co/api/datasets/genbio-ai/ProteinGYM-DMS/tree/main/singles_substitutions"
    assays = []
    errors = []
    try:
        with urlopen(Request(ref_url, headers={"User-Agent": "hnet-protein-leap2/1"}), timeout=30) as resp:
            ref_rows = list(csv.DictReader(io.StringIO(resp.read().decode("utf-8"))))
        with urlopen(Request(hf_tree_url, headers={"User-Agent": "hnet-protein-leap2/1"}), timeout=30) as resp:
            tree = json.load(resp)
        available = {
            item["path"].split("/")[-1]: item["path"]
            for item in tree
            if item.get("type") == "file" and item["path"].endswith((".tsv", ".csv"))
        }
        # Pick diverse selection types with standard 20-AA sequence lengths in [256, 768] and no exact train overlap.
        candidates = []
        for row in ref_rows:
            dms_id = row.get("DMS_id", "").strip()
            seq = row.get("target_seq", "").strip().upper()
            if not dms_id or not (256 <= len(seq) <= 768):
                continue
            if set(seq) - set(YEAST_ALPHABET) or seq in train_sequences_aa:
                continue
            fname = None
            for ext in (".tsv", ".csv"):
                if f"{dms_id}{ext}" in available:
                    fname = f"{dms_id}{ext}"
                    break
            if fname is None:
                continue
            candidates.append(dict(
                dms_id=dms_id,
                filename=fname,
                path=available[fname],
                target_seq=seq,
                selection_type=row.get("coarse_selection_type", "unknown"),
                uniprot_id=row.get("UniProt_ID", ""),
            ))

        # Balance across coarse selection types (Stability, Activity, Binding, Expression, OrganismalFitness).
        candidates.sort(key=lambda c: (c["selection_type"], c["dms_id"]))
        by_type = {}
        for c in candidates:
            by_type.setdefault(c["selection_type"], []).append(c)
        chosen = []
        while len(chosen) < max_assays and any(by_type.values()):
            for stype in sorted(list(by_type)):
                if by_type[stype] and len(chosen) < max_assays:
                    chosen.append(by_type[stype].pop(0))

        for item in chosen:
            url = f"https://huggingface.co/datasets/genbio-ai/ProteinGYM-DMS/resolve/main/{item['path']}"
            try:
                with urlopen(Request(url, headers={"User-Agent": "hnet-protein-leap2/1"}), timeout=30) as resp:
                    text = resp.read().decode("utf-8")
                delim = "\t" if item["filename"].endswith(".tsv") else ","
                mutations = []
                seq = item["target_seq"]
                for mrow in csv.DictReader(io.StringIO(text), delimiter=delim):
                    mut_str = (mrow.get("mutant") or "").strip()
                    score_str = mrow.get("DMS_score")
                    if not mut_str or ":" in mut_str or score_str in (None, ""):
                        continue
                    wt, mt = mut_str[0].upper(), mut_str[-1].upper()
                    try:
                        pos_1 = int(mut_str[1:-1])
                        score = float(score_str)
                    except ValueError:
                        continue
                    if not (1 <= pos_1 <= len(seq)) or wt not in YEAST_ALPHABET or mt not in YEAST_ALPHABET:
                        continue
                    if seq[pos_1 - 1] != wt or wt == mt or not math.isfinite(score):
                        continue
                    mutations.append([pos_1 - 1, wt, mt, score])
                if len(mutations) >= 100:
                    assays.append(dict(
                        dms_id=item["dms_id"],
                        uniprot_id=item["uniprot_id"],
                        selection_type=item["selection_type"],
                        target_seq=seq,
                        n_mutations=len(mutations),
                        mutations=mutations,
                    ))
                    print(f"  ProteinGym assay {item['dms_id']} ({item['selection_type']}): len={len(seq)}, {len(mutations)} singles", flush=True)
            except Exception as exc:
                errors.append(f"{item['dms_id']}: {exc}")
    except Exception as exc:
        errors.append(f"metadata_fetch: {exc}")

    payload = dict(assays=assays, errors=errors, count=len(assays))
    if assays:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
        tmp.replace(path)
        if commit is not None:
            commit()
    return payload


@torch.no_grad()
def evaluate_proteingym_model(model, model_kind, assays, device, tokenizer=None, batch_size=32):
    """Zero-shot masked-marginal LLR evaluation (ESM-1v protocol): 1 forward pass per unique mutated position."""
    model.eval()
    per_assay = []
    for assay in assays:
        seq_alpha = assay["target_seq"].translate(AA_TO_ALPHA)
        length = len(seq_alpha)
        base_ids = [IDS[c] for c in seq_alpha]
        unique_pos = sorted({m[0] for m in assay["mutations"]})
        logp_ws = {}
        logp_ns = {}

        for off in range(0, len(unique_pos), batch_size):
            batch_pos = unique_pos[off:off + batch_size]
            rows = []
            masked_strs = []
            for p in batch_pos:
                arr = base_ids.copy()
                arr[p] = MASK
                rows.append(torch.tensor(arr, dtype=torch.long))
                if model_kind == "bpe":
                    masked_strs.append(seq_alpha[:p] + "?" + seq_alpha[p + 1:])
            tokens = torch.stack(rows).to(device)
            lengths = [length] * len(batch_pos)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                if model_kind in ("uncompressed", "bpe"):
                    pieces = piece_batch(tokenizer, masked_strs) if model_kind == "bpe" else None
                    ws, ns, _ = model(tokens, lengths, model_kind, pieces)
                else:
                    ws, ns, _ = model(tokens, lengths)
            ws_lp = F.log_softmax(ws.float(), dim=-1)
            ns_lp = F.log_softmax(ns.float(), dim=-1)
            for idx, p in enumerate(batch_pos):
                logp_ws[p] = ws_lp[idx, p].cpu()
                logp_ns[p] = ns_lp[idx, p].cpu()

        preds_ws, preds_ns, truth = [], [], []
        for p, wt, mt, score in assay["mutations"]:
            wt_i = IDS[wt.translate(AA_TO_ALPHA)]
            mt_i = IDS[mt.translate(AA_TO_ALPHA)]
            preds_ws.append(float(logp_ws[p][mt_i] - logp_ws[p][wt_i]))
            preds_ns.append(float(logp_ns[p][mt_i] - logp_ns[p][wt_i]))
            truth.append(score)
        per_assay.append(dict(
            dms_id=assay["dms_id"],
            selection_type=assay["selection_type"],
            n_mutations=len(truth),
            spearman_with_skip=_spearman_corr(preds_ws, truth),
            spearman_no_skip=_spearman_corr(preds_ns, truth),
        ))

    mean_ws = sum(r["spearman_with_skip"] for r in per_assay) / len(per_assay) if per_assay else None
    mean_ns = sum(r["spearman_no_skip"] for r in per_assay) / len(per_assay) if per_assay else None
    return dict(mean_spearman_with_skip=mean_ws, mean_spearman_no_skip=mean_ns, assays=per_assay)


@torch.no_grad()
def evaluate_mutation_boundary_stability(model, model_kind, val_records, device, tokenizer=None,
                                         n_proteins=100, edits_per_protein=5, exclude_radius=5):
    """Measure how stable chunk boundaries (>exclude_radius from a 1-AA edit) remain under single-point mutations."""
    model.eval()
    rng = random.Random(19)
    sample = val_records[:min(n_proteins, len(val_records))]

    def get_cuts(seqs):
        lengths = list(map(len, seqs))
        if model_kind == "bpe":
            pcs = piece_batch(tokenizer, seqs)
            return [set(begin for begin, _ in item.offsets if begin > 0) for item in pcs]
        tokens = pad_sequence(
            [torch.tensor([IDS[c] for c in s], dtype=torch.long) for s in seqs],
            batch_first=True, padding_value=PAD,
        ).to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, _, spans = model(tokens, lengths)
        return [set(torch.tensor(sp.cpu().tolist()).cumsum(0)[:-1].tolist()) for sp in spans]

    jaccards = []
    change_rates = []
    for off in range(0, len(sample), 16):
        batch = sample[off:off + 16]
        wt_seqs = [r["sequence"] for r in batch]
        wt_cuts_list = get_cuts(wt_seqs)
        mut_seqs = []
        meta = []
        for idx, r in enumerate(batch):
            seq = r["sequence"]
            length = len(seq)
            positions = rng.sample(range(exclude_radius + 1, length - exclude_radius - 1),
                                   min(edits_per_protein, max(1, length - 2 * exclude_radius - 2)))
            for p in positions:
                old = seq[p]
                new = rng.choice([c for c in ALPHABET if c != old])
                mut_seqs.append(seq[:p] + new + seq[p + 1:])
                meta.append((wt_cuts_list[idx], p, length))
        mut_cuts_list = get_cuts(mut_seqs)
        for (wt_cuts, p, length), mut_cuts in zip(meta, mut_cuts_list):
            wt_far = {c for c in wt_cuts if abs(c - p) > exclude_radius}
            mut_far = {c for c in mut_cuts if abs(c - p) > exclude_radius}
            union = wt_far | mut_far
            inter = wt_far & mut_far
            jaccards.append(len(inter) / len(union) if union else 1.0)
            far_positions = max(1, length - 2 * exclude_radius - 1)
            change_rates.append(len(wt_far ^ mut_far) / far_positions)
    return dict(
        evaluated_mutations=len(jaccards),
        exclude_radius=exclude_radius,
        distant_boundary_jaccard=sum(jaccards) / len(jaccards),
        distant_cut_flip_rate=sum(change_rates) / len(change_rates),
    )


def run_leap2(groups, labeled_val, train_ann_entries, device, *,
              updates=10000, seed=19, batch_size=32, eval_every=1000, warmup_updates=500,
              checkpoint_dir=None, checkpoint_commit=None,
              leap0_dir=None, leap1_dir=None, proteingym_assays=None, metadata=None):
    train, validation = groups["train"], groups["validation"]
    checkpoint_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if checkpoint_root is not None:
        checkpoint_root.mkdir(parents=True, exist_ok=True)

    frequencies = Counter(ch for _, seq in train for ch in seq)
    probs = torch.tensor([frequencies[ch] + 1 for ch in ALPHABET], dtype=torch.float64)
    log_bits = -(probs / probs.sum()).log2()
    val_targets = span_mask_batch(validation, 173)[1]
    arm0 = log_bits[val_targets[val_targets.ne(-100)]].mean().item()
    train_log_bits = log_bits.to(device)

    probe_train_ids, probe_eval_ids, reason = probe_split(labeled_val)
    if reason is not None:
        raise RuntimeError(f"Probe B split infeasible: {reason}")
    probe_eligible = [r for r in labeled_val if r["has_ss"] or r["has_domain"]]
    ss_records = [r for r in probe_eligible if r["has_ss"]]

    rng = random.Random(seed)
    schedule = [rng.sample(train, batch_size) for _ in range(updates)]
    trained_results = []
    probe_a, probe_b_ns, probe_b_ws = {}, {}, {}
    proteingym_results = {}
    stability_results = {}

    # 1. Train the two new Leap 2 arms (no n-grams: adaptive_unsupervised vs adaptive_struct_guided).
    for arm in LEAP2_TRAIN_ARMS:
        torch.manual_seed(seed)
        model = Leap1ProteinEncoder(256, use_ngrams=False, arm="adaptive_hnet_v2").to(device)
        params = sum(p.numel() for p in model.parameters())
        router_scalars = [p for n, p in model.named_parameters() if n in ("router_bias", "router_scale")]
        other_params = [p for n, p in model.named_parameters() if n not in ("router_bias", "router_scale")]
        optimizer = torch.optim.AdamW([
            {"params": other_params, "lr": 5e-4, "weight_decay": 0.01},
            {"params": router_scalars, "lr": 5e-3, "weight_decay": 0.0},
        ])
        warmup = min(warmup_updates, updates)

        def lr_scale(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, updates - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
        times, readings, recent = [], [], []
        window_bits = window_scored = 0
        guide_loss_sum = 0.0
        guide_steps = 0
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        for update, batch in enumerate(schedule, 1):
            model.train()
            start = perf_counter()
            tokens, lengths, targets = make_batch(batch, seed * 1000 + update, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits, _, _, aux_loss, r_logits = model(
                    tokens, lengths, return_aux=True, return_router_logits=True
                )
                bpr = masked_bits(logits, targets)
                loss = bpr + aux_loss
                if arm == "adaptive_struct_guided":
                    g_loss = structural_boundary_loss(r_logits, batch, lengths, train_ann_entries, device)
                    loss = loss + 0.15 * g_loss
                    guide_loss_sum += float(g_loss.detach().item())
                    guide_steps += 1
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()

            batch_loss = bpr.detach().item()
            if not math.isfinite(batch_loss):
                raise RuntimeError(f"Nonfinite training loss in {arm} at update {update}")
            scored = targets.ne(-100).sum().item()
            uni_bits = train_log_bits[targets[targets.ne(-100)]].sum().item()
            window_bits += batch_loss * scored
            window_scored += scored
            recent.append((batch_loss * scored, uni_bits, scored))
            if len(recent) > 100:
                recent.pop(0)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(perf_counter() - start)

            if update % eval_every == 0 or update == updates:
                rec_n = sum(n for _, _, n in recent)
                rec_bpr = sum(b for b, _, _ in recent) / rec_n
                rec_uni = sum(u for _, u, _ in recent) / rec_n
                metrics = evaluate_leap1(model, validation, device, batch_size=min(batch_size, 16))
                readings.append(dict(
                    update=update,
                    train_seconds=sum(times[2:]),
                    train_bpr=window_bits / window_scored,
                    train_bpr_last100=rec_bpr,
                    train_unigram_last100=rec_uni,
                    guide_bce=(guide_loss_sum / guide_steps) if guide_steps else None,
                    **metrics,
                ))
                window_bits = window_scored = 0
                guide_loss_sum = 0.0
                guide_steps = 0
                print(
                    f"arm={arm} u={update} t={readings[-1]['train_seconds']:.1f}s "
                    f"val={metrics['with_skip']:.5f} noskip={metrics['no_skip']:.5f} "
                    f"comp={metrics['compression']:.3f}x std={metrics['span_std']:.2f} "
                    f"guide_bce={readings[-1]['guide_bce']}",
                    flush=True,
                )

        peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
        ckpt_path = None
        if checkpoint_root is not None:
            ckpt = checkpoint_root / f"leap2-{arm}-seed{seed}-update{updates}.pt"
            tmp = ckpt.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(ckpt)
            ckpt_path = str(ckpt)
            if checkpoint_commit is not None:
                checkpoint_commit()

        trained_results.append(dict(
            arm=arm, seed=seed, parameters=params, peak_cuda_bytes=peak,
            readings=readings, checkpoint=ckpt_path,
        ))

        # Run strict multi-tolerance Probe A, Probe B, ProteinGym DMS, and 1-AA stability.
        features_ns, features_ws, sizes = extract_leap1_probe(model, probe_eligible, device)
        probe_a[arm] = audit_multi_tolerance(probe_eligible, {a: [s] for a, s in sizes.items()})
        if arm == "adaptive_struct_guided":
            probe_a["random_matched_guided"] = audit_multi_tolerance(
                probe_eligible, random_chunks(probe_eligible, sizes), repeats=10
            )
        probe_b_ns[arm] = linear_probe(ss_records, features_ns, probe_train_ids, probe_eval_ids, device, epochs=15)
        probe_b_ws[arm] = linear_probe(ss_records, features_ws, probe_train_ids, probe_eval_ids, device, epochs=15)
        del features_ns, features_ws

        if proteingym_assays:
            proteingym_results[arm] = evaluate_proteingym_model(model, "leap1", proteingym_assays, device)
        stability_results[arm] = evaluate_mutation_boundary_stability(model, "leap1", labeled_val, device)
        print(
            f"Eval {arm}: SS_F1(t0/t1/t2)={probe_a[arm]['boundaries_by_tolerance']['tol_0']['secondary_structure']['f1']:.4f}/"
            f"{probe_a[arm]['boundaries_by_tolerance']['tol_1']['secondary_structure']['f1']:.4f}/"
            f"{probe_a[arm]['boundaries_by_tolerance']['tol_2']['secondary_structure']['f1']:.4f} | "
            f"SS3 ns/ws={probe_b_ns[arm]['macro_f1']:.4f}/{probe_b_ws[arm]['macro_f1']:.4f} | "
            f"Stab_J={stability_results[arm]['distant_boundary_jaccard']:.4f}",
            flush=True,
        )
        del model, optimizer, scheduler
        if device == "cuda":
            torch.cuda.empty_cache()

    # 2. Evaluate existing Leap 1 fixed_ms_plain checkpoint (no retraining!).
    if leap1_dir is not None:
        fixed_ckpt = Path(leap1_dir) / "leap1-fixed_ms_plain-seed19-update10000.pt"
        if fixed_ckpt.exists():
            m_fix = Leap1ProteinEncoder(256, use_ngrams=False, arm="fixed_ms_plain").to(device)
            m_fix.load_state_dict(torch.load(fixed_ckpt, map_location="cpu", weights_only=True), strict=True)
            f_ns, f_ws, sizes = extract_leap1_probe(m_fix, probe_eligible, device)
            probe_a["fixed_ms_10k"] = audit_multi_tolerance(probe_eligible, {a: [s] for a, s in sizes.items()})
            probe_b_ns["fixed_ms_10k"] = linear_probe(ss_records, f_ns, probe_train_ids, probe_eval_ids, device, epochs=15)
            probe_b_ws["fixed_ms_10k"] = linear_probe(ss_records, f_ws, probe_train_ids, probe_eval_ids, device, epochs=15)
            del f_ns, f_ws
            if proteingym_assays:
                proteingym_results["fixed_ms_10k"] = evaluate_proteingym_model(m_fix, "leap1", proteingym_assays, device)
            stability_results["fixed_ms_10k"] = evaluate_mutation_boundary_stability(m_fix, "leap1", labeled_val, device)
            del m_fix
            if device == "cuda":
                torch.cuda.empty_cache()

    # 3. Evaluate existing Leap 0 uncompressed & BPE 20K checkpoints on ProteinGym + boundary stability.
    if leap0_dir is not None:
        tok_path = Path(leap0_dir) / "swissprot-25k-bpe-seed19.tokenizer.json"
        bpe_tok = Tokenizer.from_file(str(tok_path)) if tok_path.exists() else None
        for arm0_name in ("uncompressed", "bpe"):
            ckpt0 = Path(leap0_dir) / f"swissprot-25k-{arm0_name}-seed19-update20000.pt"
            if not ckpt0.exists():
                continue
            m0 = ProteinEncoder(4096).to(device)
            m0.load_state_dict(torch.load(ckpt0, map_location="cpu", weights_only=True), strict=True)
            if proteingym_assays:
                proteingym_results[f"{arm0_name}_20k"] = evaluate_proteingym_model(
                    m0, arm0_name, proteingym_assays, device, tokenizer=bpe_tok
                )
            if arm0_name == "bpe" and bpe_tok is not None:
                stability_results["bpe_20k"] = evaluate_mutation_boundary_stability(
                    m0, "bpe", labeled_val, device, tokenizer=bpe_tok
                )
            del m0
            if device == "cuda":
                torch.cuda.empty_cache()

    return dict(
        **(metadata or {}),
        experiment="leap2-structure-guided-and-proteingym-dms",
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        updates=updates,
        batch_size=batch_size,
        seed=seed,
        arm0_val_unigram=arm0,
        results=trained_results,
        probe_a=probe_a,
        probe_b_no_skip=probe_b_ns,
        probe_b_with_skip=probe_b_ws,
        proteingym=proteingym_results,
        mutation_boundary_stability=stability_results,
        test_reserved=True,
    )


def preflight():
    """Verify training-only guidance isolation, multi-tolerance Probe A, ProteinGym LLR, and stability on CPU."""
    torch.set_num_threads(2)
    rng = random.Random(19)
    records = [(f"syn-{i}", "".join(rng.choices(ALPHABET, k=64 + i * 4))) for i in range(12)]
    train, val = records[:8], records[8:]

    def feat(kind, a, b):
        return dict(type=kind, location=dict(start=dict(value=a), end=dict(value=b)))

    train_entries = {}
    for acc, seq in train:
        lab = label_features(len(seq), [feat("Helix", 5, 18), feat("Beta strand", 24, 34),
                                        feat("Domain", 4, 52), feat("Active site", 28, 28)])
        train_entries[acc] = dict(transitions=lab["transitions"], domain=lab["domain"],
                                  sites=lab["site"].nonzero().flatten().tolist(),
                                  has_ss=lab["has_ss"], has_domain=lab["has_domain"])
    val_dicts, val_entries = [], {}
    for i, (acc, seq) in enumerate(val):
        val_dicts.append(dict(accession=acc, sequence=seq, group=f"pfam:{i}", original=seq))
        val_entries[acc] = dict(features=[feat("Helix", 5, 18), feat("Beta strand", 24, 34),
                                          feat("Domain", 4, 52), feat("Active site", 28, 28)])
    labeled_val = annotated_records(val_dicts, val_entries)

    # Synthetic ProteinGym assay (using YEAST_ALPHABET).
    wt_aa = "".join(rng.choices(YEAST_ALPHABET, k=64))
    syn_muts = []
    for pos in range(5, 25):
        wt = wt_aa[pos]
        mt = [c for c in YEAST_ALPHABET if c != wt][pos % 19]
        syn_muts.append([pos, wt, mt, float(pos) * 0.1])
    syn_assays = [dict(dms_id="SYN_ASSAY", selection_type="Stability", target_seq=wt_aa,
                       n_mutations=len(syn_muts), mutations=syn_muts)]

    # Verify structural boundary loss yields nonzero router gradients.
    torch.manual_seed(19)
    m = Leap1ProteinEncoder(64, use_ngrams=False, arm="adaptive_hnet_v2")
    tok, lens, _ = make_batch(train[:4], 99, "cpu")
    _, _, _, _, r_logits = m(tok, lens, return_aux=True, return_router_logits=True)
    g_loss = structural_boundary_loss(r_logits, train[:4], lens, train_entries, "cpu")
    assert math.isfinite(g_loss.item()) and g_loss.item() > 0
    g_loss.backward()
    assert m.q_proj.weight.grad is not None and m.q_proj.weight.grad.abs().sum().item() > 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        l1_dir = tmp_path / "l1"
        l0_dir = tmp_path / "l0"
        l1_dir.mkdir()
        l0_dir.mkdir()
        torch.save(Leap1ProteinEncoder(256, use_ngrams=False, arm="fixed_ms_plain").state_dict(),
                   l1_dir / "leap1-fixed_ms_plain-seed19-update10000.pt")
        tok_bpe = Tokenizer(models.BPE(unk_token="[UNK]"))
        tok_bpe.train_from_iterator((s for _, s in train),
                                    trainers.BpeTrainer(vocab_size=64, initial_alphabet=list(ALPHABET),
                                                        special_tokens=["[UNK]", "?"], show_progress=False))
        tok_bpe.save(str(l0_dir / "swissprot-25k-bpe-seed19.tokenizer.json"))
        for a0 in ("uncompressed", "bpe"):
            torch.save(ProteinEncoder(4096).state_dict(), l0_dir / f"swissprot-25k-{a0}-seed19-update20000.pt")

        out = run_leap2(
            dict(train=train, validation=val), labeled_val, train_entries, "cpu",
            updates=2, seed=19, batch_size=4, eval_every=2, warmup_updates=1,
            checkpoint_dir=tmp_path / "l2", leap0_dir=l0_dir, leap1_dir=l1_dir,
            proteingym_assays=syn_assays,
        )
        assert len(out["results"]) == 2
        assert set(out["probe_b_no_skip"]) == {"adaptive_unsupervised", "adaptive_struct_guided", "fixed_ms_10k"}
        assert set(out["proteingym"]) == {
            "adaptive_unsupervised", "adaptive_struct_guided", "fixed_ms_10k", "uncompressed_20k", "bpe_20k"
        }
        assert "tol_0" in out["probe_a"]["adaptive_struct_guided"]["boundaries_by_tolerance"]
        assert "bpe_20k" in out["mutation_boundary_stability"]
    print("Leap 2 synthetic CPU preflight passed (guidance, tol0/1/2 Probe A, Probe B, ProteinGym, stability).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.parse_args()
    preflight()
