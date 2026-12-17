"""Leap 6: Non-Kinase Multimodal Generalization on BindingDB Kd + Strict <30% BLOSUM62 Sequence-Identity Audit.

Validates the Mini-MAMMAL-HNet architecture beyond KIBA's 229 kinases on BindingDB Kd (~52K pairs across
~1,000+ diverse protein targets: GPCRs, proteases, nuclear receptors, metalloenzymes, ion channels, etc.):
  - 2 from-scratch reference anchors (seed 19): uncompressed_mammal (1x/1x), fixed_uniform_5x (5x/5x)
  - 2 pretrained 3-seed arms (seeds 19, 29, 31): pretrained_heuristic_5x_1x, pretrained_guided_prot_1x_lig
  - Strict parasail BLOSUM62 (gap 11/1) sequence-identity audit against BOTH:
      (a) KIBA's 229 kinases (isolating strictly non-kinase targets)
      (b) Swiss-Prot 25K pretraining sequences (isolating strictly <30% identity targets)
  - Non-kinase UniProt Active/Binding-Site vs Domain vs Scaffold chunk-length audit on unseen test targets.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import math
from pathlib import Path
import random
import statistics
import tempfile
from time import perf_counter
from urllib.request import Request, urlopen

import torch
from torch import nn
from torch.nn import functional as F

from protein_benchmark.leap1_run import Leap1ProteinEncoder
from protein_benchmark.leap3_mammal_dti import (
    LIG_OFFSET,
    MiniMammalHNet,
    collate_dti,
    encode_entities,
    evaluate_dti_slice,
    tokenize_smiles,
)
from protein_benchmark.leap4_mammal_transfer import (
    audit_kinase_pocket_resolution,
    fetch_kiba_val_kinase_features,
)
from protein_benchmark.leap5_hybrid_kiba_test import HybridMammalHNet
from protein_benchmark.scale_run import YEAST_ALPHABET

BINDINGDB_KD_URL = "https://dataverse.harvard.edu/api/access/datafile/4291555"
LEAP6_SCRATCH_ARMS = ("uncompressed_mammal", "fixed_uniform_5x")
LEAP6_PRETRAINED_ARMS = ("pretrained_heuristic_5x_1x", "pretrained_guided_prot_1x_lig")


def load_bindingdb_kd(cache_path="/data/bindingdb-kd-leap6-cache.json", max_prot_len=1024, max_lig_len=128, commit=None):
    """Download BindingDB_Kd TSV from Harvard Dataverse (TDC ID 4291555), deduplicate, convert Kd (nM) -> pKd."""
    path = Path(cache_path)
    if path.exists():
        print(f"Reusing BindingDB_Kd cache: {path}", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))

    print(f"Downloading BindingDB_Kd from {BINDINGDB_KD_URL}...", flush=True)
    req = Request(BINDINGDB_KD_URL, headers={"User-Agent": "Mozilla/5.0 (hnet-mammal-leap6)"})
    with urlopen(req, timeout=120) as resp:
        text = resp.read().decode("utf-8", errors="replace")

    ligands = {}
    proteins = {}
    pair_vals = defaultdict(list)
    raw_rows = 0
    for row in csv.DictReader(io.StringIO(text), delimiter="\t"):
        raw_rows += 1
        did = (row.get("ID1") or "").strip().strip('"')
        smi = (row.get("X1") or "").strip().strip('"')
        pid = (row.get("ID2") or "").strip().strip('"')
        seq = (row.get("X2") or "").strip().strip('"').upper()
        y_str = (row.get("Y") or "").strip()
        if not did or not smi or not pid or not seq or not y_str:
            continue
        if len(seq) < 64:
            continue
        try:
            kd_nm = float(y_str)
        except ValueError:
            continue
        if not math.isfinite(kd_nm) or kd_nm < 0:
            continue
        # Standard PyTDC convert_to_log(form='binding'): pKd = -log10(max(Kd_nM, 1e-3) * 1e-9).
        pkd = 9.0 - math.log10(max(kd_nm, 1e-3))
        if did not in ligands:
            ligands[did] = smi
        if pid not in proteins:
            proteins[pid] = seq[:max_prot_len]
        pair_vals[(did, pid)].append(pkd)

    # Deduplicate repeated (drug, target) assays by median pKd.
    pairs = [[did, pid, float(statistics.median(vals))] for (did, pid), vals in sorted(pair_vals.items())]
    payload = dict(
        dataset="BindingDB_Kd",
        source=BINDINGDB_KD_URL,
        raw_rows=raw_rows,
        n_drugs=len(ligands),
        n_proteins=len(proteins),
        n_pairs=len(pairs),
        max_prot_len=max_prot_len,
        max_lig_len=max_lig_len,
        ligands=ligands,
        proteins=proteins,
        pairs=pairs,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)
    if commit is not None:
        commit()
    print(f"Cached BindingDB_Kd: {len(ligands)} drugs, {len(proteins)} targets, {len(pairs)} deduplicated pairs (raw={raw_rows})", flush=True)
    return payload


def build_bindingdb_splits(bdb, seed=19):
    """Entity-disjoint 70/15/15 drug & protein split -> train, val cold slices, and locked test cold slices."""
    rng = random.Random(seed)
    drug_ids = sorted(bdb["ligands"].keys())
    prot_ids = sorted(bdb["proteins"].keys())
    rng.shuffle(drug_ids)
    rng.shuffle(prot_ids)

    def cut(items):
        n = len(items)
        n_tr = int(round(0.70 * n))
        n_va = int(round(0.15 * n))
        return set(items[:n_tr]), set(items[n_tr:n_tr + n_va]), set(items[n_tr + n_va:])

    tr_d, va_d, te_d = cut(drug_ids)
    tr_p, va_p, te_p = cut(prot_ids)
    assert not (tr_d & va_d) and not (tr_d & te_d) and not (va_d & te_d)
    assert not (tr_p & va_p) and not (tr_p & te_p) and not (va_p & te_p)

    splits = dict(train=[], val_cold_drug=[], val_cold_protein=[], val_cold_both=[])
    test_slices = dict(test_cold_drug=[], test_cold_protein=[], test_cold_both=[], test_all_reserved=[])
    for did, pid, y in bdb["pairs"]:
        if did in te_d or pid in te_p:
            test_slices["test_all_reserved"].append((did, pid, y))
            if did in te_d and pid in tr_p:
                test_slices["test_cold_drug"].append((did, pid, y))
            elif did in tr_d and pid in te_p:
                test_slices["test_cold_protein"].append((did, pid, y))
            elif did in te_d and pid in te_p:
                test_slices["test_cold_both"].append((did, pid, y))
        else:
            if did in tr_d and pid in tr_p:
                splits["train"].append((did, pid, y))
            elif did in va_d and pid in tr_p:
                splits["val_cold_drug"].append((did, pid, y))
            elif did in tr_d and pid in va_p:
                splits["val_cold_protein"].append((did, pid, y))
            elif did in va_d and pid in va_p:
                splits["val_cold_both"].append((did, pid, y))

    # Build intact SMILES vocab strictly from training drugs only.
    vocab = {}
    for did in sorted(tr_d):
        for tok in tokenize_smiles(bdb["ligands"][did])[:bdb["max_lig_len"]]:
            if tok not in vocab:
                vocab[tok] = LIG_OFFSET + len(vocab)

    ys = [y for _, _, y in splits["train"]]
    y_mean = sum(ys) / len(ys)
    y_std = math.sqrt(sum((y - y_mean) ** 2 for y in ys) / len(ys))
    meta = dict(
        seed=seed,
        drug_counts=dict(train=len(tr_d), val=len(va_d), test=len(te_d)),
        protein_counts=dict(train=len(tr_p), val=len(va_p), test=len(te_p)),
        pair_counts={k: len(v) for k, v in splits.items()},
        test_pair_counts={k: len(v) for k, v in test_slices.items()},
        smiles_vocab_size=len(vocab),
        total_vocab_size=LIG_OFFSET + len(vocab),
        train_y_mean=y_mean,
        train_y_std=y_std,
    )
    return splits, test_slices, sorted(te_p), sorted(va_p), sorted(tr_p), vocab, meta


def parallel_blosum62_audit(query_dict, ref_seqs, *, cov_threshold=0.80, workers=4):
    """Multi-threaded exact BLOSUM62 Smith-Waterman identity audit (parasail on Modal, kmer5 fallback on light CPU)."""
    try:
        import parasail
        has_parasail = True
    except ImportError:
        has_parasail = False

    ref_list = list(ref_seqs)
    t0 = perf_counter()

    def score_one(item):
        qid, qseq = item
        qlen = len(qseq)
        if has_parasail:
            prof = parasail.profile_create_16(qseq, parasail.blosum62)
            best_cov80 = 0.0
            best_any = 0.0
            for rseq in ref_list:
                res = parasail.sw_stats_striped_profile_16(prof, rseq, 11, 1)
                if res.saturated or res.length <= 0:
                    continue
                ident = res.matches / res.length
                if res.length >= 50 and ident > best_any:
                    best_any = ident
                shorter = min(qlen, len(rseq))
                if res.length >= cov_threshold * shorter and ident > best_cov80:
                    best_cov80 = ident
            return qid, dict(max_cov80_identity=best_cov80, max_any_identity=best_any)
        else:
            q_kmers = {qseq[i:i + 5] for i in range(max(1, qlen - 4))}
            best = 0.0
            for rseq in ref_list:
                if qseq == rseq:
                    best = 1.0
                    break
                r_kmers = {rseq[i:i + 5] for i in range(max(1, len(rseq) - 4))}
                ov = len(q_kmers & r_kmers) / max(1, min(len(q_kmers), len(r_kmers)))
                if ov > best:
                    best = ov
            return qid, dict(max_cov80_identity=best, max_any_identity=best)

    items = sorted(query_dict.items())
    if has_parasail and workers > 1 and len(items) > 4:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            per_query = dict(pool.map(score_one, items))
    else:
        per_query = dict(score_one(it) for it in items)

    below_30_cov80 = sorted([q for q, v in per_query.items() if v["max_cov80_identity"] < 0.30])
    below_30_any = sorted([q for q, v in per_query.items() if v["max_any_identity"] < 0.30])
    return dict(
        tool="parasail_blosum62_sw_stats_11_1" if has_parasail else "kmer5_fallback",
        queries=len(per_query),
        references=len(ref_list),
        seconds=perf_counter() - t0,
        count_below_30pct_cov80=len(below_30_cov80),
        count_below_30pct_any=len(below_30_any),
        below_30pct_cov80_ids=below_30_cov80,
        below_30pct_any_ids=below_30_any,
        per_query=per_query,
    )


def run_leap6(bdb, checkpoints, device, *, seeds=(19, 29, 31), epochs=12, batch_size=64,
              eval_every=2, swissprot_train_seqs=None, kiba_kinase_seqs=None,
              test_target_features=None, checkpoint_dir=None, checkpoint_commit=None):
    splits, test_slices, test_pids, val_pids, train_pids, vocab, meta = build_bindingdb_splits(bdb, seed=19)
    prot_enc, lig_enc = encode_entities(bdb, vocab)
    y_mean, y_std = meta["train_y_mean"], meta["train_y_std"]
    vocab_size = meta["total_vocab_size"]
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)

    # Strict BLOSUM62 audits on BindingDB test targets against BOTH KIBA kinases AND Swiss-Prot 25K pretraining!
    test_prot_dict = {pid: bdb["proteins"][pid] for pid in test_pids}
    kinase_audit = parallel_blosum62_audit(test_prot_dict, kiba_kinase_seqs or (), workers=4)
    sp_audit = parallel_blosum62_audit(test_prot_dict, swissprot_train_seqs or (), workers=4)

    non_kinase_ids = {pid for pid, v in kinase_audit["per_query"].items() if v["max_any_identity"] < 0.30}
    sp_lt30_ids = set(sp_audit["below_30pct_cov80_ids"])
    non_kinase_sp_lt30_ids = non_kinase_ids & sp_lt30_ids

    test_cp_nk = [row for row in test_slices["test_cold_protein"] if row[1] in non_kinase_ids]
    test_cp_sp30 = [row for row in test_slices["test_cold_protein"] if row[1] in sp_lt30_ids]
    test_cp_nk_sp30 = [row for row in test_slices["test_cold_protein"] if row[1] in non_kinase_sp_lt30_ids]
    test_cb_nk = [row for row in test_slices["test_cold_both"] if row[1] in non_kinase_ids]

    audit_summary = dict(
        test_targets_total=len(test_pids),
        test_targets_non_kinase=len(non_kinase_ids),
        test_targets_sp_lt30_cov80=len(sp_lt30_ids),
        test_targets_sp_lt30_any=sp_audit["count_below_30pct_any"],
        test_targets_non_kinase_and_sp_lt30=len(non_kinase_sp_lt30_ids),
        pairs_test_cp_non_kinase=len(test_cp_nk),
        pairs_test_cp_sp_lt30=len(test_cp_sp30),
        pairs_test_cp_non_kinase_sp_lt30=len(test_cp_nk_sp30),
        pairs_test_cb_non_kinase=len(test_cb_nk),
        kinase_audit_seconds=kinase_audit["seconds"],
        sp_audit_seconds=sp_audit["seconds"],
        tool=sp_audit["tool"],
    )
    print("BindingDB test homology audit:", json.dumps(audit_summary), flush=True)

    # Non-kinase target annotation subset for pocket chunk-length audit!
    nk_target_entries = {}
    if test_target_features and test_target_features.get("entries"):
        nk_target_entries = {pid: v for pid, v in test_target_features["entries"].items() if pid in non_kinase_ids}

    def eval_locked_test(model):
        out = dict(
            test_cold_drug=evaluate_dti_slice(model, test_slices["test_cold_drug"], prot_enc, lig_enc, y_mean, y_std, device, batch_size=64),
            test_cold_protein=evaluate_dti_slice(model, test_slices["test_cold_protein"], prot_enc, lig_enc, y_mean, y_std, device, batch_size=64),
            test_cold_both=evaluate_dti_slice(model, test_slices["test_cold_both"], prot_enc, lig_enc, y_mean, y_std, device, batch_size=64),
            test_all_reserved=evaluate_dti_slice(model, test_slices["test_all_reserved"], prot_enc, lig_enc, y_mean, y_std, device, batch_size=64),
        )
        out["test_mean_cold_rmse"] = (
            out["test_cold_drug"]["rmse"] + out["test_cold_protein"]["rmse"] + out["test_cold_both"]["rmse"]
        ) / 3.0
        if test_cp_nk:
            out["test_cold_protein_non_kinase"] = evaluate_dti_slice(model, test_cp_nk, prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
        if test_cp_sp30:
            out["test_cold_protein_sp_lt30"] = evaluate_dti_slice(model, test_cp_sp30, prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
        if test_cp_nk_sp30:
            out["test_cold_protein_non_kinase_sp_lt30"] = evaluate_dti_slice(model, test_cp_nk_sp30, prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
        if test_cb_nk:
            out["test_cold_both_non_kinase"] = evaluate_dti_slice(model, test_cb_nk, prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
        return out

    def train_one(arm, seed, *, is_scratch=False):
        torch.manual_seed(seed)
        rng = random.Random(seed)
        if is_scratch:
            model = MiniMammalHNet(vocab_size, 256, arm=arm).to(device)
            loaded_cnt = 0
            optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.01)
        else:
            routing = "heuristic_5x_1x" if arm == "pretrained_heuristic_5x_1x" else "adaptive_prot_1x_lig"
            load_router = arm != "pretrained_heuristic_5x_1x"
            model = HybridMammalHNet(vocab_size, 256, routing=routing, target_prot_ratio=5.0).to(device)
            src_state = torch.load(checkpoints[arm], map_location="cpu", weights_only=True)
            loaded_cnt = len(model.load_swissprot_backbone(src_state, load_router=load_router))
            router_scalars, pretrained_params, fresh_params = [], [], []
            pre_prefixes = ("local_enc.", "pool_score.", "deep.", "deep_norm.", "q_proj.", "k_proj.")
            for name, p in model.named_parameters():
                if name in ("router_bias", "router_scale"):
                    router_scalars.append(p)
                elif name.startswith(pre_prefixes):
                    pretrained_params.append(p)
                else:
                    fresh_params.append(p)
            optimizer = torch.optim.AdamW([
                {"params": pretrained_params, "lr": 1.5e-4, "weight_decay": 0.01},
                {"params": fresh_params, "lr": 6.0e-4, "weight_decay": 0.01},
                {"params": router_scalars, "lr": 3.0e-3, "weight_decay": 0.0},
            ])

        params = sum(p.numel() for p in model.parameters())
        steps_per_epoch = max(1, math.ceil(len(splits["train"]) / batch_size))
        total_steps = epochs * steps_per_epoch
        warmup = min(max(1, steps_per_epoch // 2), total_steps)

        def lr_scale(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        train_seconds = 0.0
        history = []
        best_val_rmse = float("inf")
        best_val_rec = None
        best_state = None

        for epoch in range(1, epochs + 1):
            model.train()
            order = splits["train"].copy()
            rng.shuffle(order)
            t0 = perf_counter()
            ep_loss = 0.0
            n_b = 0
            for off in range(0, len(order), batch_size):
                tokens, mods, plens, llens, ys = collate_dti(order[off:off + batch_size], prot_enc, lig_enc, device)
                y_norm = (ys - y_mean) / y_std
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    pred, aux = model(tokens, mods, plens, llens)
                    mse_loss = F.mse_loss(pred.float(), y_norm)
                    loss = mse_loss + aux
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                ep_loss += float(mse_loss.detach().item())
                n_b += 1
            if device == "cuda":
                torch.cuda.synchronize()
            train_seconds += perf_counter() - t0

            if epoch % eval_every == 0 or epoch == epochs:
                cd = evaluate_dti_slice(model, splits["val_cold_drug"], prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
                cp = evaluate_dti_slice(model, splits["val_cold_protein"], prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
                cb = evaluate_dti_slice(model, splits["val_cold_both"], prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
                mean_rmse = (cd["rmse"] + cp["rmse"] + cb["rmse"]) / 3.0
                rec = dict(
                    epoch=epoch, train_seconds=train_seconds, train_norm_mse=ep_loss / max(1, n_b),
                    mean_cold_rmse=mean_rmse, val_cold_drug=cd, val_cold_protein=cp, val_cold_both=cb,
                )
                history.append(rec)
                if mean_rmse < best_val_rmse:
                    best_val_rmse = mean_rmse
                    best_val_rec = rec
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"arm={arm} s={seed} ep={epoch:2d} t={train_seconds:5.1f}s "
                    f"VAL(d/p/b)={cd['rmse']:.4f}/{cp['rmse']:.4f}/{cb['rmse']:.4f} (mean={mean_rmse:.4f}) "
                    f"comp(p/l)={cd['protein_compression']:.2f}x/{cd['ligand_compression']:.2f}x",
                    flush=True,
                )

        model.load_state_dict(best_state, strict=True)
        locked_test = eval_locked_test(model)
        nk_pocket = None
        if not is_scratch and nk_target_entries:
            nk_pocket = audit_kinase_pocket_resolution(
                model, test_slices["test_cold_protein"] + test_slices["test_cold_both"],
                prot_enc, lig_enc, nk_target_entries, device,
            )
        print(
            f"  -> LOCKED TEST {arm} s={seed}: mean={locked_test['test_mean_cold_rmse']:.4f} "
            f"(d={locked_test['test_cold_drug']['rmse']:.4f}, p={locked_test['test_cold_protein']['rmse']:.4f}, "
            f"b={locked_test['test_cold_both']['rmse']:.4f}) | "
            f"NK_cp={locked_test.get('test_cold_protein_non_kinase', {}).get('rmse')} | "
            f"SP<30_cp={locked_test.get('test_cold_protein_sp_lt30', {}).get('rmse')}",
            flush=True,
        )

        peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
        saved_path = None
        if ckpt_root is not None and seed == seeds[0]:
            ckpt = ckpt_root / f"leap6-{arm}-seed{seed}-best.pt"
            tmp = ckpt.with_suffix(".pt.tmp")
            torch.save(best_state, tmp)
            tmp.replace(ckpt)
            saved_path = str(ckpt)
            if checkpoint_commit is not None:
                checkpoint_commit()

        rec_out = dict(
            arm=arm, seed=seed, is_scratch=is_scratch, loaded_tensor_count=loaded_cnt,
            parameters=params, peak_cuda_bytes=peak, total_train_seconds=train_seconds,
            best_val=best_val_rec, locked_test=locked_test, non_kinase_pocket_audit=nk_pocket,
            history=history, checkpoint=saved_path,
        )
        del model, optimizer, scheduler, best_state
        if device == "cuda":
            torch.cuda.empty_cache()
        return rec_out

    runs = []
    # 1. From-scratch BindingDB anchors (seed 19).
    for arm in LEAP6_SCRATCH_ARMS:
        runs.append(train_one(arm, seeds[0], is_scratch=True))
    # 2. Pretrained 3-seed arms (seeds 19, 29, 31).
    for arm in LEAP6_PRETRAINED_ARMS:
        for seed in seeds:
            runs.append(train_one(arm, seed, is_scratch=False))

    # Aggregate summary per arm.
    summary = {}
    for arm in (*LEAP6_SCRATCH_ARMS, *LEAP6_PRETRAINED_ARMS):
        arm_runs = [r for r in runs if r["arm"] == arm]
        def agg(fn):
            vals = [fn(r) for r in arm_runs]
            m = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
            return dict(mean=m, sd=sd, values=vals)
        s = dict(
            n_seeds=len(arm_runs),
            val_mean_cold_rmse=agg(lambda r: r["best_val"]["mean_cold_rmse"]),
            test_mean_cold_rmse=agg(lambda r: r["locked_test"]["test_mean_cold_rmse"]),
            test_cold_drug_rmse=agg(lambda r: r["locked_test"]["test_cold_drug"]["rmse"]),
            test_cold_drug_ci=agg(lambda r: r["locked_test"]["test_cold_drug"]["ci"]),
            test_cold_prot_rmse=agg(lambda r: r["locked_test"]["test_cold_protein"]["rmse"]),
            test_cold_prot_ci=agg(lambda r: r["locked_test"]["test_cold_protein"]["ci"]),
            test_cold_both_rmse=agg(lambda r: r["locked_test"]["test_cold_both"]["rmse"]),
            test_cold_both_ci=agg(lambda r: r["locked_test"]["test_cold_both"]["ci"]),
            prot_compression=agg(lambda r: r["locked_test"]["test_cold_drug"]["protein_compression"]),
            lig_compression=agg(lambda r: r["locked_test"]["test_cold_drug"]["ligand_compression"]),
            train_seconds=agg(lambda r: r["total_train_seconds"]),
            peak_mib=agg(lambda r: (r["peak_cuda_bytes"] or 0) / 1048576),
        )
        for subkey, outkey in (
            ("test_cold_protein_non_kinase", "test_cp_non_kinase_rmse"),
            ("test_cold_protein_sp_lt30", "test_cp_sp_lt30_rmse"),
            ("test_cold_protein_non_kinase_sp_lt30", "test_cp_non_kinase_sp_lt30_rmse"),
        ):
            if all(subkey in r["locked_test"] for r in arm_runs):
                s[outkey] = agg(lambda r, sk=subkey: r["locked_test"][sk]["rmse"])
                s[outkey.replace("_rmse", "_ci")] = agg(lambda r, sk=subkey: r["locked_test"][sk]["ci"])
        summary[arm] = s

    return dict(
        experiment="leap6-bindingdb-kd-non-kinase-generalization-lt30-audit",
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        seeds=list(seeds),
        epochs=epochs,
        batch_size=batch_size,
        meta=meta,
        homology_audit_summary=audit_summary,
        summary=summary,
        runs=runs,
        test_unlocked_once=True,
    )


def preflight():
    """Verify BindingDB split, non-kinase & <30% homology slices, pocket audit, and all 4 arms on synthetic data."""
    torch.set_num_threads(2)
    rng = random.Random(19)
    smiles_pool = [
        "Cc1ccc(CNS(=O)(=O)c2ccc(S(N)(=O)=O)s2)cc1",
        "COc1ccc(CNS(=O)(=O)c2ccc(S(N)(=O)=O)s2)cc1",
        "CC1=CC=C(C=C1)NC(=O)C2=CC=C(C=C2)Cl",
        "C1CCN(CC1)C(=O)C2=CC=C(S2)[nH]c3ccccc3",
    ]
    ligands = {f"D{i}": smiles_pool[i % len(smiles_pool)] + ("C" * (i % 4)) for i in range(24)}
    proteins = {f"T{i}": "".join(rng.choices(YEAST_ALPHABET, k=80 + (i % 5) * 10)) for i in range(24)}
    pairs = [[d, p, 7.0 + rng.uniform(-1.5, 1.5)] for d in ligands for p in proteins if rng.random() < 0.55]
    bdb = dict(dataset="SYN_BDB", max_prot_len=1024, max_lig_len=128, ligands=ligands, proteins=proteins, pairs=pairs)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpts = {}
        for arm in LEAP6_PRETRAINED_ARMS:
            src = Leap1ProteinEncoder(256, use_ngrams=False, arm="fixed_ms_plain" if "heuristic" in arm else "adaptive_hnet_v2")
            p = tmp_path / f"{arm}.pt"
            torch.save(src.state_dict(), p)
            ckpts[arm] = p

        feats = dict(entries={
            pid: dict(length=len(seq), site_positions=[18, 19, 20],
                      domain_positions=list(range(12, 60)), helix_positions=list(range(15, 28)),
                      strand_positions=list(range(35, 45)))
            for pid, seq in proteins.items()
        })
        out = run_leap6(
            bdb, ckpts, "cpu", seeds=(19,), epochs=2, batch_size=16, eval_every=2,
            swissprot_train_seqs=[proteins["T0"]], kiba_kinase_seqs=[proteins["T1"]],
            test_target_features=feats, checkpoint_dir=tmp_path / "out",
        )
        assert len(out["runs"]) == 4
        assert out["homology_audit_summary"]["test_targets_non_kinase"] > 0
        assert out["homology_audit_summary"]["test_targets_sp_lt30_cov80"] > 0
        for r in out["runs"]:
            if not r["is_scratch"]:
                assert abs(r["locked_test"]["test_cold_drug"]["ligand_compression"] - 1.0) < 1e-6
                assert r["non_kinase_pocket_audit"]["annotated_kinases"] > 0
    print("Leap 6 BindingDB Kd synthetic CPU preflight passed (all 4 arms, non-kinase & <30% audit, pocket audit).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.parse_args()
    preflight()
