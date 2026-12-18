"""Rung 2 (E): Zero-Shot Non-Kinase Binding-Site Discovery + Single-Checkpoint Test-Time Compression Dial.

Reuses Rung 1 BindingDB Kd checkpoints + Leap 2 Swiss-Prot pretrained checkpoints (zero full retraining):
  1. Part 1 (Zero-Shot Non-Kinase Binding-Site Audit):
     - Evaluates 100% sequence-only router signals (p_raw, p_win3, inv_span) on the recovered strict
       non-kinase BindingDB test targets (confirmed non-kinase by BOTH BLOSUM62 cov80 vs KIBA 229 kinases
       AND UniProt protein families/domains) that have UniProt Active/Binding site annotations.
     - Compares Rung 1 Guided (3 seeds), Zero-Shot Pretrained Swiss-Prot Guided (Leap 2, before any DTI
       fine-tuning), Zero-Shot Pretrained Swiss-Prot Unsupervised (Leap 2), Empirical Swiss-Prot Train
       AA-Propensity baseline (raw & 3-residue window), and Random baseline.
     - Reports tie-aware pooled micro-AUROC/AP, per-protein macro-AUROC/AP, AP lift over base rate,
       chunk-length ratios (non-domain scaffold vs active/binding sites), and per-family breakdowns.
  2. Part 2 (Single-Checkpoint Test-Time Compression Dial 2x -> 10x):
     - Calibrates `router_bias_shift` strictly on BindingDB validation (zero test tuning!) to dial ONE
       trained Rung 1 Guided checkpoint across ~2x, 3x, native (~5x), 7.5x, and 10x protein compression.
     - Evaluates locked BindingDB test RMSE/CI + synced CUDA inference latency (ms/batch) & peak VRAM (MiB)
       against Rung 1 Uncompressed (1x), Scratch Fixed-5x, and Pretrained Heuristic-5x on the same GPU,
       plus a synthetic L=512 -> 2048 aa sequence-length scaling micro-benchmark.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import tempfile
from time import perf_counter

import torch

from protein_benchmark.leap1_run import Leap1ProteinEncoder
from protein_benchmark.leap3_mammal_dti import (
    AA_OFFSET,
    PAD_ID,
    SEP_ID,
    MiniMammalHNet,
    _concordance_index as concordance_index,
    collate_dti,
    encode_entities,
)
from protein_benchmark.leap6_bindingdb_generalization import build_bindingdb_splits
from protein_benchmark.rung1_bindingdb_ood import ModularMammalHNet, RUNG1_SEEDS
from protein_benchmark.scale_run import ALPHABET, IDS, PAD, YEAST_ALPHABET

DIAL_TARGETS = (2.0, 3.0, 5.0, 7.5, 10.0)


def exact_auroc(scores, labels):
    """Exact tie-aware Mann-Whitney / ROC-AUC (matches sklearn.metrics.roc_auc_score)."""
    n_pos = sum(1 for y in labels if y)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    buckets = defaultdict(lambda: [0, 0])
    for s, y in zip(scores, labels):
        buckets[float(s)][1 if y else 0] += 1
    rank = 0.0
    pos_rank_sum = 0.0
    for s in sorted(buckets):
        neg_c, pos_c = buckets[s]
        tot = neg_c + pos_c
        avg_rank = rank + 0.5 * (tot + 1.0)
        pos_rank_sum += pos_c * avg_rank
        rank += tot
    return (pos_rank_sum - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg)


def exact_average_precision(scores, labels):
    """Exact tie-aware Average Precision (step precision-recall integral matching sklearn)."""
    n_pos = sum(1 for y in labels if y)
    if n_pos == 0:
        return None
    buckets = defaultdict(lambda: [0, 0])
    for s, y in zip(scores, labels):
        buckets[float(s)][1 if y else 0] += 1
    tp = 0
    seen = 0
    ap = 0.0
    for s in sorted(buckets, reverse=True):
        neg_c, pos_c = buckets[s]
        tp += pos_c
        seen += neg_c + pos_c
        if pos_c > 0:
            ap += (pos_c / n_pos) * (tp / seen)
    return ap


def smooth_win3(vals):
    n = len(vals)
    if n == 0:
        return []
    out = []
    for i in range(n):
        lo = max(0, i - 1)
        hi = min(n, i + 2)
        out.append(sum(vals[lo:hi]) / (hi - lo))
    return out


def spans_to_per_residue_len(spans, expected_len):
    res = []
    for sp in spans:
        res.extend([sp] * sp)
    if len(res) != expected_len:
        raise ValueError(f"Span sum {len(res)} != expected length {expected_len}")
    return res


def compute_swissprot_aa_site_propensity(sp_train_pairs, train_features_entries):
    """Compute empirical P(active/binding site | AA) strictly from Swiss-Prot 25K train annotations."""
    alpha_to_aa = str.maketrans(ALPHABET, YEAST_ALPHABET)
    aa_total = Counter()
    aa_site = Counter()
    used_proteins = 0
    for acc, seq_alpha in sp_train_pairs:
        feat = train_features_entries.get(acc)
        if not feat:
            continue
        sites = feat.get("sites", [])
        if not sites:
            continue
        seq = seq_alpha.translate(alpha_to_aa)
        used_proteins += 1
        site_set = set(sites)
        for i, ch in enumerate(seq):
            aa_total[ch] += 1
            if i in site_set:
                aa_site[ch] += 1
    global_rate = sum(aa_site.values()) / max(1, sum(aa_total.values()))
    # Laplace-smoothed empirical site probability per amino acid.
    prop = {
        ch: (aa_site[ch] + 1.0 * global_rate) / (aa_total[ch] + 1.0)
        for ch in YEAST_ALPHABET
    }
    return prop, global_rate, used_proteins


def extract_mammal_sequence_only_signals(model, target_ids, prot_enc, device, batch_size=32):
    """100% sequence-only protein router signals from ModularMammalHNet (lig_lens=0 -> zero ligand input)."""
    model.eval()
    signals = {}
    with torch.no_grad():
        for off in range(0, len(target_ids), batch_size):
            batch_ids = target_ids[off:off + batch_size]
            seqs = [prot_enc[pid] for pid in batch_ids]
            plens = [len(s) for s in seqs]
            max_len = max(plens) + 1  # +1 for <SEP>; zero ligand tokens!
            tokens = torch.full((len(batch_ids), max_len), PAD_ID, dtype=torch.long, device=device)
            mods = torch.full((len(batch_ids), max_len), 3, dtype=torch.long, device=device)
            for row, s in enumerate(seqs):
                pl = len(s)
                tokens[row, :pl] = torch.tensor(s, dtype=torch.long, device=device)
                mods[row, :pl] = 0
                tokens[row, pl] = SEP_ID
                mods[row, pl] = 1
            pl_t = torch.tensor(plens, dtype=torch.long, device=device)
            ll_t = torch.zeros(len(batch_ids), dtype=torch.long, device=device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                _, _, p_spans, _, p_probs = model(tokens, mods, pl_t, ll_t, return_router_probs=True)
            for pid, pl, spans, probs in zip(batch_ids, plens, p_spans, p_probs):
                per_res_len = spans_to_per_residue_len(spans, pl)
                signals[pid] = dict(
                    p_raw=probs,
                    p_win3=smooth_win3(probs),
                    inv_span=[1.0 / float(x) for x in per_res_len],
                    span_len=per_res_len,
                    mean_compression=pl / max(1, len(spans)),
                )
    return signals


def extract_leap2_sequence_only_signals(model, target_ids, seq_dict, device, batch_size=32):
    """100% sequence-only protein router signals from Leap 2 Swiss-Prot encoder (pre-DTI zero-shot)."""
    aa_to_alpha = str.maketrans(YEAST_ALPHABET, ALPHABET)
    model.eval()
    signals = {}
    with torch.no_grad():
        for off in range(0, len(target_ids), batch_size):
            batch_ids = target_ids[off:off + batch_size]
            enc = []
            for pid in batch_ids:
                s_alpha = seq_dict[pid].translate(aa_to_alpha)
                enc.append([IDS.get(ch, 0) for ch in s_alpha])
            plens = [len(e) for e in enc]
            max_len = max(plens)
            tokens = torch.full((len(batch_ids), max_len), PAD, dtype=torch.long, device=device)
            for row, e in enumerate(enc):
                tokens[row, :len(e)] = torch.tensor(e, dtype=torch.long, device=device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                _, _, sizes, r_logits = model(tokens, plens, return_router_logits=True)
            probs_batch = torch.sigmoid(r_logits.float())
            for row, (pid, pl, spans_t) in enumerate(zip(batch_ids, plens, sizes)):
                spans = spans_t.cpu().tolist()
                p_list = probs_batch[row, :pl].detach().cpu().tolist()
                p_list[0] = 1.0
                per_res_len = spans_to_per_residue_len(spans, pl)
                signals[pid] = dict(
                    p_raw=p_list,
                    p_win3=smooth_win3(p_list),
                    inv_span=[1.0 / float(x) for x in per_res_len],
                    span_len=per_res_len,
                    mean_compression=pl / max(1, len(spans)),
                )
    return signals


def evaluate_site_discovery(signals_by_pid, target_entries, *, exclude_pos0=True):
    """Score zero-shot residue-level binding/active-site discovery + chunk-length resolution ratio."""
    metric_keys = ("p_raw", "p_win3", "inv_span")
    pooled_scores = {k: [] for k in metric_keys}
    pooled_labels = []
    macro_auroc = {k: [] for k in metric_keys}
    macro_ap = {k: [] for k in metric_keys}

    site_spans, dom_nonsite_spans, nondom_spans = [], [], []
    compressions = []
    fam_buckets = defaultdict(lambda: dict(targets=0, site_spans=[], nondom_spans=[], macro_auroc_p_win3=[]))

    evaluated_targets = 0
    for pid, info in sorted(target_entries.items()):
        sig = signals_by_pid.get(pid)
        if sig is None:
            continue
        L = info["length"]
        site_set = set(info.get("site_positions", []))
        dom_set = set(info.get("domain_positions", []))
        start_i = 1 if exclude_pos0 else 0
        labels = [i in site_set for i in range(start_i, L)]
        if not any(labels) or all(labels):
            continue
        evaluated_targets += 1
        pooled_labels.extend(labels)
        if "mean_compression" in sig:
            compressions.append(sig["mean_compression"])

        fam = (info.get("protein_family") or "").strip() or "(unannotated)"
        fam_rec = fam_buckets[fam]
        fam_rec["targets"] += 1

        for k in metric_keys:
            if k not in sig:
                continue
            sc = sig[k][start_i:L]
            pooled_scores[k].extend(sc)
            a = exact_auroc(sc, labels)
            p = exact_average_precision(sc, labels)
            if a is not None:
                macro_auroc[k].append(a)
                if k == "p_win3":
                    fam_rec["macro_auroc_p_win3"].append(a)
            if p is not None:
                macro_ap[k].append(p)

        if "span_len" in sig:
            sl = sig["span_len"]
            for i in range(L):
                v = sl[i]
                if i in site_set:
                    site_spans.append(v)
                    fam_rec["site_spans"].append(v)
                elif i in dom_set:
                    dom_nonsite_spans.append(v)
                else:
                    nondom_spans.append(v)
                    fam_rec["nondom_spans"].append(v)

    base_rate = sum(1 for y in pooled_labels if y) / max(1, len(pooled_labels))
    signals_out = {}
    for k in metric_keys:
        if not pooled_scores[k]:
            continue
        mi_auc = exact_auroc(pooled_scores[k], pooled_labels)
        mi_ap = exact_average_precision(pooled_scores[k], pooled_labels)
        ma_auc = sum(macro_auroc[k]) / max(1, len(macro_auroc[k]))
        ma_ap = sum(macro_ap[k]) / max(1, len(macro_ap[k]))
        signals_out[k] = dict(
            micro_auroc=mi_auc,
            micro_ap=mi_ap,
            micro_ap_lift=(mi_ap / base_rate) if (mi_ap is not None and base_rate > 0) else None,
            macro_auroc=ma_auc,
            macro_ap=ma_ap,
        )

    def _stats(arr):
        if not arr:
            return None
        s = sorted(arr)
        return dict(mean=sum(s) / len(s), median=float(s[len(s) // 2]), count=len(s))

    site_st = _stats(site_spans)
    dom_st = _stats(dom_nonsite_spans)
    nondom_st = _stats(nondom_spans)
    ratio_nondom = (nondom_st["mean"] / site_st["mean"]) if (site_st and nondom_st and site_st["mean"] > 0) else None
    ratio_dom = (dom_st["mean"] / site_st["mean"]) if (site_st and dom_st and site_st["mean"] > 0) else None

    top_fams = []
    for fam, rec in sorted(fam_buckets.items(), key=lambda kv: (-kv[1]["targets"], kv[0]))[:10]:
        ss = rec["site_spans"]
        ns = rec["nondom_spans"]
        aucs = rec["macro_auroc_p_win3"]
        top_fams.append(dict(
            family=fam,
            targets=rec["targets"],
            macro_auroc_p_win3=(sum(aucs) / len(aucs)) if aucs else None,
            site_mean_span=(sum(ss) / len(ss)) if ss else None,
            nondom_mean_span=(sum(ns) / len(ns)) if ns else None,
            scaffold_to_site_ratio=((sum(ns) / len(ns)) / (sum(ss) / len(ss))) if (ss and ns and sum(ss) > 0) else None,
        ))

    return dict(
        evaluated_targets=evaluated_targets,
        total_residues=len(pooled_labels),
        positive_site_residues=sum(1 for y in pooled_labels if y),
        base_rate=base_rate,
        mean_compression=(sum(compressions) / len(compressions)) if compressions else None,
        signals=signals_out,
        chunk_resolution=dict(
            active_binding_site=site_st,
            domain_non_site=dom_st,
            non_domain_scaffold=nondom_st,
            scaffold_to_site_ratio=ratio_nondom,
            domain_to_site_ratio=ratio_dom,
        ),
        top_families=top_fams,
    )


def evaluate_slice_with_dial(model, pairs, prot_enc, lig_enc, y_mean, y_std, device, *,
                             batch_size=64, router_bias_shift=0.0, max_block_override=None,
                             use_dial_kwargs=True):
    model.eval()
    preds, trues = [], []
    prot_toks = prot_chunks = lig_toks = lig_chunks = 0
    with torch.no_grad():
        for off in range(0, len(pairs), batch_size):
            tokens, mods, plens, llens, ys = collate_dti(pairs[off:off + batch_size], prot_enc, lig_enc, device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                if use_dial_kwargs:
                    pred, _, stats = model(
                        tokens, mods, plens, llens, return_stats=True,
                        router_bias_shift=router_bias_shift, max_block_override=max_block_override,
                    )
                else:
                    pred, _, stats = model(tokens, mods, plens, llens, return_stats=True)
            preds.extend((pred.float().cpu() * y_std + y_mean).tolist())
            trues.extend(ys.cpu().tolist())
            prot_toks += stats["prot_tokens"]
            prot_chunks += stats["prot_chunks"]
            lig_toks += stats["lig_tokens"]
            lig_chunks += stats["lig_chunks"]
    n = max(1, len(trues))
    mse = sum((p - y) ** 2 for p, y in zip(preds, trues)) / n
    return dict(
        count=len(trues),
        rmse=math.sqrt(mse),
        ci=concordance_index(trues, preds),
        protein_compression=prot_toks / max(1, prot_chunks),
        ligand_compression=lig_toks / max(1, lig_chunks),
    )


def measure_val_compression(model, val_pairs, prot_enc, lig_enc, device, *,
                            router_bias_shift=0.0, max_block_override=None, batch_size=64):
    model.eval()
    prot_toks = prot_chunks = 0
    with torch.no_grad():
        for off in range(0, len(val_pairs), batch_size):
            tokens, mods, plens, llens, _ = collate_dti(val_pairs[off:off + batch_size], prot_enc, lig_enc, device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                _, _, stats = model(
                    tokens, mods, plens, llens, return_stats=True,
                    router_bias_shift=router_bias_shift, max_block_override=max_block_override,
                )
            prot_toks += stats["prot_tokens"]
            prot_chunks += stats["prot_chunks"]
    return prot_toks / max(1, prot_chunks)


def calibrate_dial_on_val(model, val_pairs, prot_enc, lig_enc, device, target_ratio, *,
                          max_block_override=None, batch_size=64):
    """Binary-search router_bias_shift strictly on validation to hit target protein compression.

    Higher bias_shift -> more boundaries -> LOWER compression ratio.
    Lower bias_shift -> fewer boundaries -> HIGHER compression ratio.
    """
    lo, hi = -8.0, +8.0
    best_shift = 0.0
    best_ratio = measure_val_compression(
        model, val_pairs, prot_enc, lig_enc, device,
        router_bias_shift=0.0, max_block_override=max_block_override, batch_size=batch_size,
    )
    best_err = abs(best_ratio - target_ratio)
    for _ in range(11):
        mid = 0.5 * (lo + hi)
        r = measure_val_compression(
            model, val_pairs, prot_enc, lig_enc, device,
            router_bias_shift=mid, max_block_override=max_block_override, batch_size=batch_size,
        )
        err = abs(r - target_ratio)
        if err < best_err:
            best_err = err
            best_shift = mid
            best_ratio = r
        # If realized compression r > target_ratio, we compressed TOO MUCH -> need MORE cuts -> increase shift.
        if r > target_ratio:
            lo = mid
        else:
            hi = mid
    return best_shift, best_ratio


def benchmark_inference_hardware(model, batches, device, *,
                                 router_bias_shift=0.0, max_block_override=None,
                                 use_dial_kwargs=True, warmup=3):
    """Synced GPU inference latency (ms/batch, pairs/sec) & peak CUDA VRAM on identical pre-collated batches."""
    model.eval()
    if not batches:
        return dict(ms_per_batch=0.0, pairs_per_sec=0.0, peak_mib=0.0)
    with torch.no_grad():
        for i in range(min(warmup, len(batches))):
            tokens, mods, plens, llens, _ = batches[i]
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                if use_dial_kwargs:
                    model(tokens, mods, plens, llens,
                          router_bias_shift=router_bias_shift, max_block_override=max_block_override)
                else:
                    model(tokens, mods, plens, llens)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = perf_counter()
        total_pairs = 0
        for tokens, mods, plens, llens, _ in batches:
            total_pairs += tokens.shape[0]
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                if use_dial_kwargs:
                    model(tokens, mods, plens, llens,
                          router_bias_shift=router_bias_shift, max_block_override=max_block_override)
                else:
                    model(tokens, mods, plens, llens)
        if device == "cuda":
            torch.cuda.synchronize()
            peak_mib = torch.cuda.max_memory_allocated() / 1048576.0
        else:
            peak_mib = 0.0
        elapsed = perf_counter() - t0
    return dict(
        n_batches=len(batches),
        n_pairs=total_pairs,
        total_seconds=elapsed,
        ms_per_batch=1000.0 * elapsed / max(1, len(batches)),
        pairs_per_sec=total_pairs / max(1e-9, elapsed),
        peak_mib=peak_mib,
    )


def benchmark_length_scaling(uncomp_model, guided_model, vocab_size, device, dial_settings,
                             lengths=(512, 1024, 2048), batch_size=16, lig_len=48, repeats=5):
    """Measure synced inference latency & peak VRAM across L=512..2048 aa for 1x vs dialed Guided."""
    rng = random.Random(19)
    results = []
    for L in lengths:
        seqlen = L + 1 + lig_len
        tokens = torch.full((batch_size, seqlen), PAD_ID, dtype=torch.long, device=device)
        mods = torch.full((batch_size, seqlen), 3, dtype=torch.long, device=device)
        for b in range(batch_size):
            tokens[b, :L] = torch.tensor([AA_OFFSET + rng.randrange(20) for _ in range(L)], device=device)
            mods[b, :L] = 0
            tokens[b, L] = SEP_ID
            mods[b, L] = 1
            tokens[b, L + 1:L + 1 + lig_len] = torch.tensor(
                [AA_OFFSET + 20 + rng.randrange(max(1, vocab_size - AA_OFFSET - 20)) for _ in range(lig_len)],
                device=device,
            )
            mods[b, L + 1:L + 1 + lig_len] = 2
        plens = torch.full((batch_size,), L, dtype=torch.long, device=device)
        llens = torch.full((batch_size,), lig_len, dtype=torch.long, device=device)
        dummy_y = torch.zeros(batch_size, device=device)
        batches = [(tokens, mods, plens, llens, dummy_y)] * repeats

        row = dict(prot_len=L, lig_len=lig_len, batch_size=batch_size, arms={})
        row["arms"]["uncompressed_1x"] = benchmark_inference_hardware(
            uncomp_model, batches, device, use_dial_kwargs=False, warmup=2,
        )
        for label, shift, mb in dial_settings:
            row["arms"][label] = benchmark_inference_hardware(
                guided_model, batches, device,
                router_bias_shift=shift, max_block_override=mb, use_dial_kwargs=True, warmup=2,
            )
        results.append(row)
    return results


def run_rung2(bdb, homology_audit, rich_test_annotations, rung1_ckpts, leap2_ckpts, device, *,
              seeds=RUNG1_SEEDS, batch_size=64, sp_train_pairs=None, sp_train_features=None,
              dial_targets=DIAL_TARGETS, scaling_lengths=(512, 1024, 2048), scaling_batch_size=16):
    splits, test_slices, test_pids, val_pids, _, vocab, meta = build_bindingdb_splits(bdb, seed=19)
    prot_enc, lig_enc = encode_entities(bdb, vocab)
    y_mean, y_std = meta["train_y_mean"], meta["train_y_std"]
    vocab_size = meta["total_vocab_size"]

    # Recover strict non-kinase BindingDB test targets (cov80 AND UniProt non-kinase) + <30% SP subset.
    test_sp_lt30_ids = set(homology_audit["test_vs_swissprot"]["below_30pct_cov80_ids"])
    test_cov80_nk_ids = set(homology_audit["test_vs_kiba_kinases"]["below_30pct_cov80_ids"])
    uniprot_entries = rich_test_annotations.get("entries", {})
    test_uniprot_nk_ids = {pid for pid, info in uniprot_entries.items() if not info.get("is_uniprot_kinase", False)}
    test_strict_nk_ids = test_cov80_nk_ids & test_uniprot_nk_ids if test_uniprot_nk_ids else test_cov80_nk_ids
    test_nk_sp30_ids = test_strict_nk_ids & test_sp_lt30_ids

    strict_nk_entries = {pid: uniprot_entries[pid] for pid in sorted(test_strict_nk_ids) if pid in uniprot_entries}
    strict_nk_sp30_entries = {pid: uniprot_entries[pid] for pid in sorted(test_nk_sp30_ids) if pid in uniprot_entries}
    all_test_entries = {pid: uniprot_entries[pid] for pid in sorted(test_pids) if pid in uniprot_entries}
    nk_target_ids = sorted(strict_nk_entries)

    print(
        f"=== Rung 2 Part 1: Zero-Shot Non-Kinase Pocket Discovery "
        f"(strict NK targets={len(strict_nk_entries)}, NK+SP<30%={len(strict_nk_sp30_entries)}) ===",
        flush=True,
    )

    # 1a. Empirical Swiss-Prot AA-propensity baseline (trained strictly on Swiss-Prot 25K train).
    aa_prop_eval = {}
    aa_prop_meta = None
    if sp_train_pairs is not None and sp_train_features is not None:
        prop_table, global_rate, used_prots = compute_swissprot_aa_site_propensity(
            sp_train_pairs, sp_train_features.get("entries", {}),
        )
        aa_prop_meta = dict(used_swissprot_train_proteins=used_prots, swissprot_site_base_rate=global_rate, table=prop_table)
        aa_sigs = {}
        for pid in all_test_entries:
            seq = bdb["proteins"][pid]
            raw = [prop_table.get(ch, global_rate) for ch in seq]
            aa_sigs[pid] = dict(p_raw=raw, p_win3=smooth_win3(raw))
        aa_prop_eval["strict_non_kinase"] = evaluate_site_discovery(aa_sigs, strict_nk_entries)
        if strict_nk_sp30_entries:
            aa_prop_eval["strict_nk_sp_lt30"] = evaluate_site_discovery(aa_sigs, strict_nk_sp30_entries)
        aa_prop_eval["all_test_targets"] = evaluate_site_discovery(aa_sigs, all_test_entries)
        print(
            f"  AA-propensity baseline (strict NK): micro_AUROC={aa_prop_eval['strict_non_kinase']['signals']['p_raw']['micro_auroc']:.4f} "
            f"(win3={aa_prop_eval['strict_non_kinase']['signals']['p_win3']['micro_auroc']:.4f})",
            flush=True,
        )

    # 1b. Pretrained Swiss-Prot Zero-Shot Routers (Leap 2, ZERO BindingDB fine-tuning!).
    pocket_results = dict(
        cohort_meta=dict(
            strict_non_kinase_targets=len(strict_nk_entries),
            strict_nk_with_sites=sum(1 for v in strict_nk_entries.values() if v.get("site_positions")),
            strict_nk_sp_lt30_targets=len(strict_nk_sp30_entries),
            strict_nk_sp_lt30_with_sites=sum(1 for v in strict_nk_sp30_entries.values() if v.get("site_positions")),
        ),
        aa_propensity_baseline=dict(meta=aa_prop_meta, eval=aa_prop_eval),
        zero_shot_swissprot={},
        rung1_finetuned_guided={},
    )
    for zname, zpath in leap2_ckpts.items():
        l2_model = Leap1ProteinEncoder(256, use_ngrams=False, arm="adaptive_hnet_v2").to(device)
        l2_model.load_state_dict(torch.load(zpath, map_location="cpu", weights_only=True), strict=True)
        sigs = extract_leap2_sequence_only_signals(l2_model, sorted(all_test_entries), bdb["proteins"], device)
        res = dict(
            strict_non_kinase=evaluate_site_discovery(sigs, strict_nk_entries),
            all_test_targets=evaluate_site_discovery(sigs, all_test_entries),
        )
        if strict_nk_sp30_entries:
            res["strict_nk_sp_lt30"] = evaluate_site_discovery(sigs, strict_nk_sp30_entries)
        pocket_results["zero_shot_swissprot"][zname] = res
        snk = res["strict_non_kinase"]
        print(
            f"  Zero-shot {zname} (strict NK, n={snk['evaluated_targets']}): "
            f"p_win3 micro_AUROC={snk['signals']['p_win3']['micro_auroc']:.4f} "
            f"macro_AUROC={snk['signals']['p_win3']['macro_auroc']:.4f} "
            f"AP_lift={snk['signals']['p_win3']['micro_ap_lift']:.2f}x "
            f"ratio={snk['chunk_resolution']['scaffold_to_site_ratio']}",
            flush=True,
        )
        del l2_model
        if device == "cuda":
            torch.cuda.empty_cache()

    # 1c. Rung 1 BindingDB-Finetuned Guided Checkpoints (all 3 seeds, 100% sequence-only inference!).
    guided_models = {}
    for seed in seeds:
        gpath = rung1_ckpts["guided"][seed]
        m = ModularMammalHNet(vocab_size, 256, routing="adaptive_prot_1x_lig").to(device)
        m.load_state_dict(torch.load(gpath, map_location="cpu", weights_only=True), strict=True)
        m.eval()
        guided_models[seed] = m
        sigs = extract_mammal_sequence_only_signals(m, sorted(all_test_entries), prot_enc, device)
        res = dict(
            strict_non_kinase=evaluate_site_discovery(sigs, strict_nk_entries),
            all_test_targets=evaluate_site_discovery(sigs, all_test_entries),
        )
        if strict_nk_sp30_entries:
            res["strict_nk_sp_lt30"] = evaluate_site_discovery(sigs, strict_nk_sp30_entries)
        pocket_results["rung1_finetuned_guided"][f"seed{seed}"] = res
        snk = res["strict_non_kinase"]
        print(
            f"  Rung1 Guided s={seed} (strict NK, n={snk['evaluated_targets']}): "
            f"p_win3 micro_AUROC={snk['signals']['p_win3']['micro_auroc']:.4f} "
            f"macro_AUROC={snk['signals']['p_win3']['macro_auroc']:.4f} "
            f"AP_lift={snk['signals']['p_win3']['micro_ap_lift']:.2f}x "
            f"ratio={snk['chunk_resolution']['scaffold_to_site_ratio']}",
            flush=True,
        )

    # Aggregate 3-seed Rung 1 Guided pocket discovery metrics.
    def _agg_pocket(subset_key, sig_key, field):
        vals = [
            pocket_results["rung1_finetuned_guided"][f"seed{s}"][subset_key]["signals"][sig_key][field]
            for s in seeds
            if subset_key in pocket_results["rung1_finetuned_guided"][f"seed{s}"]
            and sig_key in pocket_results["rung1_finetuned_guided"][f"seed{s}"][subset_key]["signals"]
            and pocket_results["rung1_finetuned_guided"][f"seed{s}"][subset_key]["signals"][sig_key][field] is not None
        ]
        if not vals:
            return None
        mean = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
        return dict(mean=mean, sd=sd, values=vals)

    pocket_summary = {}
    for sub in ("strict_non_kinase", "strict_nk_sp_lt30", "all_test_targets"):
        ratios = [
            pocket_results["rung1_finetuned_guided"][f"seed{s}"][sub]["chunk_resolution"]["scaffold_to_site_ratio"]
            for s in seeds
            if sub in pocket_results["rung1_finetuned_guided"][f"seed{s}"]
            and pocket_results["rung1_finetuned_guided"][f"seed{s}"][sub]["chunk_resolution"]["scaffold_to_site_ratio"] is not None
        ]
        site_means = [
            pocket_results["rung1_finetuned_guided"][f"seed{s}"][sub]["chunk_resolution"]["active_binding_site"]["mean"]
            for s in seeds
            if sub in pocket_results["rung1_finetuned_guided"][f"seed{s}"]
            and pocket_results["rung1_finetuned_guided"][f"seed{s}"][sub]["chunk_resolution"]["active_binding_site"] is not None
        ]
        pocket_summary[sub] = dict(
            p_raw_micro_auroc=_agg_pocket(sub, "p_raw", "micro_auroc"),
            p_win3_micro_auroc=_agg_pocket(sub, "p_win3", "micro_auroc"),
            p_win3_macro_auroc=_agg_pocket(sub, "p_win3", "macro_auroc"),
            p_win3_micro_ap=_agg_pocket(sub, "p_win3", "micro_ap"),
            p_win3_ap_lift=_agg_pocket(sub, "p_win3", "micro_ap_lift"),
            inv_span_micro_auroc=_agg_pocket(sub, "inv_span", "micro_auroc"),
            scaffold_to_site_ratio=(
                dict(mean=sum(ratios) / len(ratios),
                     sd=math.sqrt(sum((v - sum(ratios) / len(ratios)) ** 2 for v in ratios) / len(ratios)),
                     values=ratios)
                if ratios else None
            ),
            site_mean_span=(
                dict(mean=sum(site_means) / len(site_means),
                     sd=math.sqrt(sum((v - sum(site_means) / len(site_means)) ** 2 for v in site_means) / len(site_means)),
                     values=site_means)
                if site_means else None
            ),
        )
    pocket_results["rung1_guided_3seed_summary"] = pocket_summary

    # =========================================================================
    # Part 2: Single-Checkpoint Test-Time Compression Dial (2x -> 10x)
    # =========================================================================
    print("\n=== Rung 2 Part 2: Test-Time Compression Dial (Val-Calibrated -> Locked Test Pareto) ===", flush=True)
    val_calib_pairs = splits["val_cold_drug"] + splits["val_cold_protein"]
    test_cp_strict_nk = [row for row in test_slices["test_cold_protein"] if row[1] in test_strict_nk_ids]
    test_cp_sp30 = [row for row in test_slices["test_cold_protein"] if row[1] in test_sp_lt30_ids]

    # Pre-collate fixed test batches once for deterministic apples-to-apples GPU timing & VRAM profiling.
    timing_pairs = test_slices["test_all_reserved"][:min(len(test_slices["test_all_reserved"]), batch_size * 40)]
    timing_batches = [
        collate_dti(timing_pairs[off:off + batch_size], prot_enc, lig_enc, device)
        for off in range(0, len(timing_pairs), batch_size)
    ]

    def eval_all_test_dial(model, *, shift=0.0, max_block_override=None, use_dial_kwargs=True):
        cd = evaluate_slice_with_dial(
            model, test_slices["test_cold_drug"], prot_enc, lig_enc, y_mean, y_std, device,
            batch_size=batch_size, router_bias_shift=shift, max_block_override=max_block_override,
            use_dial_kwargs=use_dial_kwargs,
        )
        cp = evaluate_slice_with_dial(
            model, test_slices["test_cold_protein"], prot_enc, lig_enc, y_mean, y_std, device,
            batch_size=batch_size, router_bias_shift=shift, max_block_override=max_block_override,
            use_dial_kwargs=use_dial_kwargs,
        )
        cb = evaluate_slice_with_dial(
            model, test_slices["test_cold_both"], prot_enc, lig_enc, y_mean, y_std, device,
            batch_size=batch_size, router_bias_shift=shift, max_block_override=max_block_override,
            use_dial_kwargs=use_dial_kwargs,
        )
        out = dict(
            test_mean_cold_rmse=(cd["rmse"] + cp["rmse"] + cb["rmse"]) / 3.0,
            test_cold_drug=cd,
            test_cold_protein=cp,
            test_cold_both=cb,
            prot_compression=cd["protein_compression"],
            lig_compression=cd["ligand_compression"],
        )
        if test_cp_strict_nk:
            out["test_cp_strict_non_kinase"] = evaluate_slice_with_dial(
                model, test_cp_strict_nk, prot_enc, lig_enc, y_mean, y_std, device,
                batch_size=batch_size, router_bias_shift=shift, max_block_override=max_block_override,
                use_dial_kwargs=use_dial_kwargs,
            )
        if test_cp_sp30:
            out["test_cp_sp_lt30"] = evaluate_slice_with_dial(
                model, test_cp_sp30, prot_enc, lig_enc, y_mean, y_std, device,
                batch_size=batch_size, router_bias_shift=shift, max_block_override=max_block_override,
                use_dial_kwargs=use_dial_kwargs,
            )
        return out

    # Reference baselines on identical timing_batches (Uncompressed 1x, Fixed-5x, Pretrained Heuristic-5x).
    reference_arms = {}
    uncomp_model = MiniMammalHNet(vocab_size, 256, arm="uncompressed_mammal").to(device)
    uncomp_model.load_state_dict(torch.load(rung1_ckpts["uncompressed"], map_location="cpu", weights_only=True), strict=True)
    reference_arms["uncompressed_mammal_1x"] = dict(
        test=eval_all_test_dial(uncomp_model, use_dial_kwargs=False),
        hardware=benchmark_inference_hardware(uncomp_model, timing_batches, device, use_dial_kwargs=False),
    )

    fixed_model = MiniMammalHNet(vocab_size, 256, arm="fixed_uniform_5x").to(device)
    fixed_model.load_state_dict(torch.load(rung1_ckpts["fixed_5x"], map_location="cpu", weights_only=True), strict=True)
    reference_arms["fixed_uniform_5x"] = dict(
        test=eval_all_test_dial(fixed_model, use_dial_kwargs=False),
        hardware=benchmark_inference_hardware(fixed_model, timing_batches, device, use_dial_kwargs=False),
    )
    del fixed_model

    heur_model = ModularMammalHNet(vocab_size, 256, routing="heuristic_5x_1x").to(device)
    heur_model.load_state_dict(torch.load(rung1_ckpts["heuristic"], map_location="cpu", weights_only=True), strict=True)
    reference_arms["pretrained_heuristic_5x_1x"] = dict(
        test=eval_all_test_dial(heur_model, use_dial_kwargs=True),
        hardware=benchmark_inference_hardware(heur_model, timing_batches, device, use_dial_kwargs=True),
    )
    del heur_model

    # Dial sweep across all 3 seeds of Rung 1 Guided checkpoint.
    dial_labels = ["native_0shift"] + [f"dial_{r:g}x" for r in dial_targets]
    dial_per_seed = {f"seed{s}": {} for s in seeds}
    seed0_scaling_specs = []
    for seed in seeds:
        gm = guided_models[seed]
        # 1) Exact native unshifted operating point.
        native_val_r = measure_val_compression(gm, val_calib_pairs, prot_enc, lig_enc, device,
                                               router_bias_shift=0.0, max_block_override=None, batch_size=batch_size)
        native_test = eval_all_test_dial(gm, shift=0.0, max_block_override=None)
        native_hw = benchmark_inference_hardware(gm, timing_batches, device,
                                                 router_bias_shift=0.0, max_block_override=None)
        dial_per_seed[f"seed{seed}"]["native_0shift"] = dict(
            target_ratio=None, max_block_override=8, calibrated_shift=0.0,
            val_compression=native_val_r, test=native_test, hardware=native_hw,
        )
        print(
            f"  Dial s={seed} native (shift=0.00): val_r={native_val_r:.2f}x test_r={native_test['prot_compression']:.2f}x "
            f"mean_RMSE={native_test['test_mean_cold_rmse']:.4f} ms/b={native_hw['ms_per_batch']:.2f} vram={native_hw['peak_mib']:.0f}MiB",
            flush=True,
        )

        # 2) Val-calibrated dial points from 2x -> 10x.
        for r_target in dial_targets:
            lbl = f"dial_{r_target:g}x"
            mb = max(8, int(round(r_target * 1.8)))
            shift, val_r = calibrate_dial_on_val(
                gm, val_calib_pairs, prot_enc, lig_enc, device, r_target,
                max_block_override=mb, batch_size=batch_size,
            )
            d_test = eval_all_test_dial(gm, shift=shift, max_block_override=mb)
            d_hw = benchmark_inference_hardware(
                gm, timing_batches, device, router_bias_shift=shift, max_block_override=mb,
            )
            dial_per_seed[f"seed{seed}"][lbl] = dict(
                target_ratio=r_target, max_block_override=mb, calibrated_shift=shift,
                val_compression=val_r, test=d_test, hardware=d_hw,
            )
            if seed == seeds[0] and r_target in (2.0, 5.0, 10.0):
                seed0_scaling_specs.append((lbl, shift, mb))
            print(
                f"  Dial s={seed} {lbl} (shift={shift:+.2f}, mb={mb}): val_r={val_r:.2f}x test_r={d_test['prot_compression']:.2f}x "
                f"mean_RMSE={d_test['test_mean_cold_rmse']:.4f} cp={d_test['test_cold_protein']['rmse']:.4f} "
                f"ms/b={d_hw['ms_per_batch']:.2f} vram={d_hw['peak_mib']:.0f}MiB",
                flush=True,
            )

    # Aggregate 3-seed Pareto curve summary.
    uncomp_ms = reference_arms["uncompressed_mammal_1x"]["hardware"]["ms_per_batch"]
    uncomp_vram = reference_arms["uncompressed_mammal_1x"]["hardware"]["peak_mib"]
    dial_summary = {}
    for lbl in dial_labels:
        recs = [dial_per_seed[f"seed{s}"][lbl] for s in seeds]
        def _agg(fn):
            vals = [fn(r) for r in recs]
            m = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
            return dict(mean=m, sd=sd, values=vals)
        ms_agg = _agg(lambda r: r["hardware"]["ms_per_batch"])
        vram_agg = _agg(lambda r: r["hardware"]["peak_mib"])
        dial_summary[lbl] = dict(
            target_ratio=recs[0]["target_ratio"],
            max_block_override=recs[0]["max_block_override"],
            calibrated_shift=_agg(lambda r: r["calibrated_shift"]),
            val_compression=_agg(lambda r: r["val_compression"]),
            test_prot_compression=_agg(lambda r: r["test"]["prot_compression"]),
            test_lig_compression=_agg(lambda r: r["test"]["lig_compression"]),
            test_mean_cold_rmse=_agg(lambda r: r["test"]["test_mean_cold_rmse"]),
            test_cold_drug_rmse=_agg(lambda r: r["test"]["test_cold_drug"]["rmse"]),
            test_cold_prot_rmse=_agg(lambda r: r["test"]["test_cold_protein"]["rmse"]),
            test_cold_both_rmse=_agg(lambda r: r["test"]["test_cold_both"]["rmse"]),
            test_cp_strict_nk_rmse=(
                _agg(lambda r: r["test"]["test_cp_strict_non_kinase"]["rmse"])
                if all("test_cp_strict_non_kinase" in r["test"] for r in recs) else None
            ),
            test_cp_sp_lt30_rmse=(
                _agg(lambda r: r["test"]["test_cp_sp_lt30"]["rmse"])
                if all("test_cp_sp_lt30" in r["test"] for r in recs) else None
            ),
            ms_per_batch=ms_agg,
            speedup_vs_uncompressed=uncomp_ms / max(1e-9, ms_agg["mean"]),
            peak_mib=vram_agg,
            vram_reduction_pct=(1.0 - vram_agg["mean"] / max(1e-9, uncomp_vram)) * 100.0 if uncomp_vram > 0 else 0.0,
        )

    # Sequence-length inference scaling micro-benchmark (512 -> 2048 aa).
    length_scaling = benchmark_length_scaling(
        uncomp_model, guided_models[seeds[0]], vocab_size, device, seed0_scaling_specs,
        lengths=scaling_lengths, batch_size=scaling_batch_size,
    )

    return dict(
        experiment="rung2-zero-shot-pocket-discovery-and-compression-dial",
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        seeds=list(seeds),
        part1_zero_shot_pocket_discovery=pocket_results,
        part2_test_time_compression_dial=dict(
            reference_arms=reference_arms,
            dial_summary=dial_summary,
            dial_per_seed=dial_per_seed,
            length_scaling=length_scaling,
        ),
    )


def preflight():
    """Verify exact tie-aware AUROC/AP, sequence-only router extraction, AA baseline, and val-calibrated dial on CPU."""
    torch.set_num_threads(2)
    # Unit-test exact tie-aware AUROC & AP first.
    assert abs(exact_auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) - 0.75) < 1e-9
    assert abs(exact_auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) - 0.50) < 1e-9
    assert abs(exact_average_precision([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) - 1.0) < 1e-9

    rng = random.Random(19)
    smiles_pool = [
        "Cc1ccc(CNS(=O)(=O)c2ccc(S(N)(=O)=O)s2)cc1",
        "COc1ccc(CNS(=O)(=O)c2ccc(S(N)(=O)=O)s2)cc1",
        "CC1=CC=C(C=C1)NC(=O)C2=CC=C(C=C2)Cl",
        "C1CCN(CC1)C(=O)C2=CC=C(S2)[nH]c3ccccc3",
    ]
    ligands = {f"D{i}": smiles_pool[i % len(smiles_pool)] + ("C" * (i % 4)) for i in range(20)}
    proteins = {f"T{i}": "".join(rng.choices(YEAST_ALPHABET, k=80 + (i % 4) * 12)) for i in range(20)}
    pairs = [[d, p, 7.0 + rng.uniform(-1.5, 1.5)] for d in ligands for p in proteins if rng.random() < 0.5]
    bdb = dict(dataset="SYN_BDB", max_prot_len=1024, max_lig_len=128, ligands=ligands, proteins=proteins, pairs=pairs)
    _, _, test_pids, val_pids, _, _, meta = build_bindingdb_splits(bdb, seed=19)
    vocab_size = meta["total_vocab_size"]

    hom = dict(
        val_vs_swissprot=dict(below_30pct_cov80_ids=list(val_pids)),
        test_vs_swissprot=dict(below_30pct_cov80_ids=list(test_pids)),
        test_vs_kiba_kinases=dict(below_30pct_cov80_ids=list(test_pids)),
    )
    rich = dict(entries={
        pid: dict(length=len(proteins[pid]), protein_family="G-protein coupled receptor 1 family",
                  domain_descriptions=[], is_uniprot_kinase=False,
                  site_positions=[15, 16, 17, 42, 43], domain_positions=list(range(10, 65)),
                  helix_positions=list(range(12, 30)), strand_positions=list(range(40, 50)))
        for pid in test_pids
    })
    alpha_map = str.maketrans(YEAST_ALPHABET, ALPHABET)
    sp_train_pairs = [(f"SP{i}", proteins[f"T{i}"].translate(alpha_map)) for i in range(10)]
    sp_train_feats = dict(entries={f"SP{i}": dict(sites=[5, 12, 25]) for i in range(10)})

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        g_p = tp / "guided_s19.pt"
        u_p = tp / "uncomp.pt"
        f_p = tp / "fixed.pt"
        h_p = tp / "heur.pt"
        l2_g = tp / "l2_guided.pt"
        torch.save(ModularMammalHNet(vocab_size, 256, routing="adaptive_prot_1x_lig").state_dict(), g_p)
        torch.save(MiniMammalHNet(vocab_size, 256, arm="uncompressed_mammal").state_dict(), u_p)
        torch.save(MiniMammalHNet(vocab_size, 256, arm="fixed_uniform_5x").state_dict(), f_p)
        torch.save(ModularMammalHNet(vocab_size, 256, routing="heuristic_5x_1x").state_dict(), h_p)
        torch.save(Leap1ProteinEncoder(256, use_ngrams=False, arm="adaptive_hnet_v2").state_dict(), l2_g)

        out = run_rung2(
            bdb, hom, rich,
            rung1_ckpts=dict(guided={19: g_p}, uncompressed=u_p, fixed_5x=f_p, heuristic=h_p),
            leap2_ckpts={"leap2_struct_guided": l2_g},
            device="cpu", seeds=(19,), batch_size=16,
            sp_train_pairs=sp_train_pairs, sp_train_features=sp_train_feats,
            dial_targets=(2.0, 5.0, 10.0), scaling_lengths=(64, 128), scaling_batch_size=4,
        )
        p1 = out["part1_zero_shot_pocket_discovery"]
        assert p1["rung1_finetuned_guided"]["seed19"]["strict_non_kinase"]["evaluated_targets"] > 0
        assert p1["aa_propensity_baseline"]["eval"]["strict_non_kinase"]["signals"]["p_raw"]["micro_auroc"] is not None
        p2 = out["part2_test_time_compression_dial"]["dial_summary"]
        assert p2["dial_10x"]["test_prot_compression"]["mean"] > p2["dial_2x"]["test_prot_compression"]["mean"]
        assert abs(p2["dial_10x"]["test_lig_compression"]["mean"] - 1.0) < 1e-6
    print("Rung 2 synthetic CPU preflight passed (AUROC/AP, zero-shot pocket discovery, AA baseline, 2x-10x dial).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.parse_args()
    preflight()
