"""Leap 5: Hybrid Pretrained Adaptive Protein H-Net (~5x) + Uncompressed 1.0x Intact Ligand on KIBA (3-seed)
plus ONE-TIME locked evaluation on the reserved 24,263 KIBA test pairs and strict BLOSUM62 homology audit.

Fixes Leap 4's 2.13x ligand over-compression drag by restricting the pretrained protein router strictly
to protein tokens (targeting matched 5.0x protein compression) while keeping all small-molecule ligand
tokens at exact 1.00x intact chemical resolution.
"""

import argparse
import json
import math
from pathlib import Path
import random
import tempfile
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from protein_benchmark.leap1_run import Leap1ProteinEncoder, MultiScaleLocalEncoder, enforce_max_span_vectorized
from protein_benchmark.leap3_mammal_dti import (
    AA_OFFSET,
    PAD_ID,
    MiniMammalHNet,
    build_cold_splits,
    collate_dti,
    encode_entities,
    evaluate_dti_slice,
)
from protein_benchmark.leap4_mammal_transfer import (
    audit_kinase_pocket_resolution,
    fetch_kiba_val_kinase_features,
)
from protein_benchmark.scale_run import YEAST_ALPHABET, sinusoid

LEAP5_ARMS = (
    "pretrained_heuristic_5x_1x",
    "pretrained_unsup_prot_1x_lig",
    "pretrained_guided_prot_1x_lig",
)


class HybridMammalHNet(nn.Module):
    """Unified [PROTEIN] <SEP> [LIGAND] H-Net: adaptive ~5x protein chunking + exact 1.0x intact ligand."""

    def __init__(self, vocab_size, width=256, *, routing="adaptive_prot_1x_lig", target_prot_ratio=5.0, max_block=8):
        super().__init__()
        self.width = width
        self.routing = routing  # "heuristic_5x_1x" or "adaptive_prot_1x_lig"
        self.target_prot_ratio = target_prot_ratio
        self.max_block = max_block

        self.embed = nn.Embedding(vocab_size, width, padding_idx=PAD_ID)
        self.mod_embed = nn.Embedding(4, width, padding_idx=3)
        self.local_enc = MultiScaleLocalEncoder(width)
        self.local_drop = nn.Dropout(0.1)

        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        nn.init.eye_(self.q_proj.weight)
        nn.init.eye_(self.k_proj.weight)
        nn.init.zeros_(self.q_proj.bias)
        nn.init.zeros_(self.k_proj.bias)
        self.router_scale = nn.Parameter(torch.tensor(4.0))
        self.router_bias = nn.Parameter(torch.tensor(-0.85))

        self.pool_score = nn.Linear(width, 1)
        layer = nn.TransformerEncoderLayer(width, 8, dim_feedforward=1024, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.deep = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        self.deep_norm = nn.LayerNorm(width)

        self.prot_readout = nn.Linear(width, 1)
        self.lig_readout = nn.Linear(width, 1)
        self.head = nn.Sequential(
            nn.Linear(3 * width, width),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(width, 1),
        )
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.mod_embed.weight, std=0.02)
        with torch.no_grad():
            self.embed.weight[PAD_ID].zero_()
            self.mod_embed.weight[3].zero_()

    def load_swissprot_backbone(self, state_dict, *, load_router=False):
        loaded = []
        with torch.no_grad():
            if "embed.weight" in state_dict and state_dict["embed.weight"].shape[0] >= 20:
                self.embed.weight[AA_OFFSET:AA_OFFSET + 20].copy_(state_dict["embed.weight"][:20])
                loaded.append("embed_aa20")
            own = self.state_dict()
            prefixes = ["local_enc.", "pool_score.", "deep_norm."] + [f"deep.layers.{i}." for i in range(4)]
            if load_router:
                prefixes.extend(["q_proj.", "k_proj.", "router_scale", "router_bias"])
            for k, v in own.items():
                if any(k.startswith(p) for p in prefixes) and k in state_dict and state_dict[k].shape == v.shape:
                    v.copy_(state_dict[k])
                    loaded.append(k)
        return loaded

    def _heuristic_boundaries(self, prot_lens, lig_lens, seqlen, device):
        bsz = len(prot_lens)
        pos = torch.arange(seqlen, device=device)
        b = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
        for row, (pl, ll) in enumerate(zip(prot_lens.tolist(), lig_lens.tolist())):
            cnt = max(1, math.ceil(pl / 5))
            b[row, pos[:cnt] * pl // cnt] = 1.0
            b[row, pl] = 1.0
            b[row, pl + 1:pl + 1 + ll] = 1.0
        return b

    def forward(self, tokens, mod_ids, prot_lens, lig_lens, *, return_stats=False, return_spans=False):
        dev = tokens.device
        bsz, seqlen = tokens.shape
        pos_idx = torch.arange(seqlen, device=dev)
        total_lens = prot_lens + 1 + lig_lens
        valid_pos = pos_idx.unsqueeze(0) < total_lens.unsqueeze(1)
        pad_mask = ~valid_pos
        pad_3d = pad_mask.unsqueeze(-1)
        is_sep_3d = (mod_ids == 1).unsqueeze(-1)
        is_prot = valid_pos & (mod_ids == 0)
        is_lig = valid_pos & (mod_ids == 2)

        lig_rel = (pos_idx.unsqueeze(0) - (prot_lens.unsqueeze(1) + 1)).clamp_min(0)
        local_pos = torch.where(mod_ids == 2, lig_rel, pos_idx.unsqueeze(0))
        positions = 0.1 * sinusoid(local_pos, self.width)

        embedded = (self.embed(tokens) + self.mod_embed(mod_ids) + positions).masked_fill(pad_3d, 0.0)
        local = self.local_enc(embedded, pad_3d | is_sep_3d)
        local = torch.where(is_sep_3d, embedded, local)
        local_reg = self.local_drop(local).masked_fill(pad_3d, 0.0)

        aux_loss = local.new_zeros(())
        p_full = None
        ste_conf = None

        if self.routing == "heuristic_5x_1x":
            b = self._heuristic_boundaries(prot_lens, lig_lens, seqlen, dev)
        elif self.routing == "adaptive_prot_1x_lig":
            q = self.q_proj(local[:, 1:]).float()
            k = self.k_proj(local[:, :-1]).float()
            cos = F.cosine_similarity(q, k, dim=-1)
            logits_b = self.router_scale.float().clamp(0.25, 10.0) * (1.0 - cos) + self.router_bias.float()
            p_int = torch.sigmoid(logits_b)
            p_full = F.pad(p_int, (1, 0), value=1.0).masked_fill(pad_mask, 0.0)

            # Force exact 1.0x resolution on <SEP> and ALL ligand tokens; route ONLY interior protein tokens!
            forced = (pos_idx.unsqueeze(0) == 0) | (mod_ids == 1) | is_lig
            forced = forced & valid_pos

            raw_prot_b = ((p_full >= 0.5) & is_prot).float()
            raw_prot_b[:, 0] = 1.0
            prot_b = enforce_max_span_vectorized(raw_prot_b, p_full, is_prot, block=self.max_block)
            b = torch.where(forced, torch.ones_like(prot_b), prot_b).masked_fill(pad_mask, 0.0)

            # Router STE applied strictly to routable protein positions (ligand untouched at 1.0!).
            routable = is_prot & (pos_idx.unsqueeze(0) > 0)
            conf = torch.where(routable, b * p_full + (1.0 - b) * (1.0 - p_full), torch.ones_like(p_full))
            ste_conf = 1.0 + (conf - conf.detach())
            if self.training and routable.any():
                n_ratio = self.target_prot_ratio
                f_actual = b[routable].detach().mean()
                g_prob = p_full[routable].mean()
                ratio_loss = (n_ratio / (n_ratio - 1.0)) * (
                    (n_ratio - 1.0) * f_actual * g_prob + (1.0 - f_actual) * (1.0 - g_prob)
                )
                aux_loss = 0.15 * ratio_loss
        else:
            raise ValueError(f"Unknown routing mode: {self.routing}")

        chunk_id = (b.long().cumsum(dim=1) - 1).clamp_min(0)
        counts = b.long().sum(dim=1)
        max_chunks = int(counts.max().item())
        flat_id = (torch.arange(bsz, device=dev).unsqueeze(1) * max_chunks + chunk_id).masked_fill(pad_mask, 0).reshape(-1)
        valid_flat = valid_pos.reshape(-1)
        total_chunks = bsz * max_chunks

        scores_flat = self.pool_score(local_reg).squeeze(-1).float().reshape(-1)
        scores_masked = torch.where(valid_flat, scores_flat, torch.full_like(scores_flat, -1e9))
        maxima = torch.full((total_chunks,), -1e9, device=dev, dtype=torch.float32)
        maxima.scatter_reduce_(0, flat_id, scores_masked.detach(), reduce="amax", include_self=True)
        numer = torch.where(valid_flat, (scores_flat - maxima[flat_id]).clamp(max=20.0).exp(), torch.zeros_like(scores_flat))
        denom = torch.zeros(total_chunks, device=dev, dtype=torch.float32).scatter_add_(0, flat_id, numer).clamp_min(1e-8)
        attn = numer / denom[flat_id]

        local_for_pool = local_reg * ste_conf.unsqueeze(-1).to(local_reg.dtype) if ste_conf is not None else local_reg
        pooled_flat = torch.zeros((total_chunks, self.width), device=dev, dtype=torch.float32)
        pooled_flat.index_add_(0, flat_id, local_for_pool.reshape(-1, self.width).float() * attn.unsqueeze(-1))
        compact = pooled_flat.view(bsz, max_chunks, self.width).to(local_reg.dtype)

        if p_full is not None:
            chunk_p = torch.zeros(total_chunks, device=dev, dtype=torch.float32)
            is_start = (b > 0.5).reshape(-1) & valid_flat
            # On ligand/<SEP> chunks, p_effective = 1.0 (detached); on protein chunks, p_full flows gradient cleanly.
            p_eff = torch.where(is_prot, p_full, torch.ones_like(p_full))
            chunk_p.scatter_add_(0, flat_id, torch.where(is_start, p_eff.reshape(-1), torch.zeros_like(scores_flat)))
            p_chunk = chunk_p.view(bsz, max_chunks).clamp(0.0, 1.0)
            compact = compact * (1.0 + (p_chunk - p_chunk.detach())).unsqueeze(-1).to(compact.dtype)

        pos_flat = local_pos.reshape(-1).float()
        pos_sum = torch.zeros(total_chunks, device=dev, dtype=torch.float32).scatter_add_(
            0, flat_id, torch.where(valid_flat, pos_flat, torch.zeros_like(pos_flat))
        )
        span_lens_flat = torch.zeros(total_chunks, device=dev, dtype=torch.float32).scatter_add_(
            0, flat_id, valid_flat.float()
        )
        centers = (pos_sum / span_lens_flat.clamp_min(1.0)).view(bsz, max_chunks)
        compact = compact + 0.1 * sinusoid(centers, self.width).to(compact.dtype)

        chunk_mod = torch.zeros(total_chunks, device=dev, dtype=torch.long)
        is_start_mask = (b > 0.5).reshape(-1) & valid_flat
        chunk_mod.scatter_(0, flat_id[is_start_mask], mod_ids.reshape(-1)[is_start_mask])
        chunk_mod = chunk_mod.view(bsz, max_chunks)

        chunk_pad = torch.arange(max_chunks, device=dev).unsqueeze(0) >= counts.unsqueeze(1)
        processed = self.deep_norm(self.deep(compact, src_key_padding_mask=chunk_pad))

        prot_mask = (~chunk_pad) & (chunk_mod == 0)
        lig_mask = (~chunk_pad) & (chunk_mod == 2)
        p_w = F.softmax(self.prot_readout(processed).squeeze(-1).float().masked_fill(~prot_mask, -1e9), dim=-1)
        l_w = F.softmax(self.lig_readout(processed).squeeze(-1).float().masked_fill(~lig_mask, -1e9), dim=-1)
        prot_vec = (processed.float() * p_w.unsqueeze(-1)).sum(dim=1)
        lig_vec = (processed.float() * l_w.unsqueeze(-1)).sum(dim=1)
        joint = torch.cat((prot_vec, lig_vec, prot_vec * lig_vec), dim=-1).to(processed.dtype)
        pred = self.head(joint).squeeze(-1)

        if return_spans:
            span_lens = span_lens_flat.long().view(bsz, max_chunks)
            prot_spans = [span_lens[r][prot_mask[r]].cpu().tolist() for r in range(bsz)]
            lig_spans = [span_lens[r][lig_mask[r]].cpu().tolist() for r in range(bsz)]
            return pred, aux_loss, prot_spans, lig_spans
        if return_stats:
            stats = dict(
                prot_tokens=int(prot_lens.sum().item()),
                prot_chunks=int(prot_mask.sum().item()),
                lig_tokens=int(lig_lens.sum().item()),
                lig_chunks=int(lig_mask.sum().item()),
                total_chunks=int(counts.sum().item()),
            )
            return pred, aux_loss, stats
        return pred, aux_loss


def build_full_kiba_splits(kiba, seed=19):
    """Exact same entity-disjoint 75/15/10 split as Leap 3 & 4, now also exposing the locked test slices."""
    splits, vocab, meta = build_cold_splits(kiba, seed=seed)
    rng = random.Random(seed)
    drug_ids = sorted(kiba["ligands"].keys())
    prot_ids = sorted(kiba["proteins"].keys())
    rng.shuffle(drug_ids)
    rng.shuffle(prot_ids)

    def cut(items):
        n = len(items)
        n_tr = int(round(0.75 * n))
        n_va = int(round(0.15 * n))
        return set(items[:n_tr]), set(items[n_tr:n_tr + n_va]), set(items[n_tr + n_va:])

    tr_d, va_d, te_d = cut(drug_ids)
    tr_p, va_p, te_p = cut(prot_ids)
    test_slices = dict(test_cold_drug=[], test_cold_protein=[], test_cold_both=[], test_all_reserved=[])
    for did, pid, y in kiba["pairs"]:
        if did in te_d or pid in te_p:
            test_slices["test_all_reserved"].append((did, pid, y))
            if did in te_d and pid in tr_p:
                test_slices["test_cold_drug"].append((did, pid, y))
            elif did in tr_d and pid in te_p:
                test_slices["test_cold_protein"].append((did, pid, y))
            elif did in te_d and pid in te_p:
                test_slices["test_cold_both"].append((did, pid, y))
    assert len(test_slices["test_all_reserved"]) == splits["test_reserved_count"]
    meta["test_pair_counts"] = {k: len(v) for k, v in test_slices.items()}
    return splits, test_slices, sorted(te_p), sorted(tr_p), vocab, meta


def blosum62_max_identity_audit(query_dict, ref_seqs, *, cov_threshold=0.80):
    """Exact BLOSUM62 Smith-Waterman local alignment audit (repo standard: gap open 11, extend 1).

    Computes for each query protein:
      - max_cov80_identity: max sequence identity among hits covering >=80% of the shorter sequence
      - max_any_identity:   max sequence identity among any local alignment of >=50 aligned positions
    Uses `parasail` when available (Modal worker); falls back to exact k-mer overlap on lightweight CPU preflights.
    """
    try:
        import parasail
        has_parasail = True
    except ImportError:
        has_parasail = False

    ref_list = list(ref_seqs)
    per_query = {}
    t0 = perf_counter()
    if has_parasail:
        for qid, qseq in sorted(query_dict.items()):
            qlen = len(qseq)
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
            per_query[qid] = dict(max_cov80_identity=best_cov80, max_any_identity=best_any)
    else:
        # Lightweight deterministic fallback for synthetic CPU preflight without parasail wheel.
        for qid, qseq in sorted(query_dict.items()):
            q_kmers = {qseq[i:i + 5] for i in range(max(1, len(qseq) - 4))}
            best = 0.0
            for rseq in ref_list:
                if qseq == rseq:
                    best = 1.0
                    break
                r_kmers = {rseq[i:i + 5] for i in range(max(1, len(rseq) - 4))}
                ov = len(q_kmers & r_kmers) / max(1, min(len(q_kmers), len(r_kmers)))
                if ov > best:
                    best = ov
            per_query[qid] = dict(max_cov80_identity=best, max_any_identity=best)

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


def run_leap5(kiba, checkpoints, device, *, seeds=(19, 29, 31), epochs=10, batch_size=64,
              eval_every=2, swissprot_train_seqs=None, val_kinase_features=None,
              test_kinase_features=None, leap3_dir=None, checkpoint_dir=None, checkpoint_commit=None):
    splits, test_slices, test_pids, train_pids, vocab, meta = build_full_kiba_splits(kiba, seed=19)
    prot_enc, lig_enc = encode_entities(kiba, vocab)
    y_mean, y_std = meta["train_y_mean"], meta["train_y_std"]
    vocab_size = meta["total_vocab_size"]
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)

    # Strict BLOSUM62 homology audit of KIBA's 23 locked test kinases against Swiss-Prot 25K pretraining & KIBA train!
    test_prot_dict = {pid: kiba["proteins"][pid] for pid in test_pids}
    train_prot_seqs = [kiba["proteins"][pid] for pid in train_pids]
    sp_audit = blosum62_max_identity_audit(test_prot_dict, swissprot_train_seqs or ())
    kiba_tr_audit = blosum62_max_identity_audit(test_prot_dict, train_prot_seqs)
    sp_lt30 = set(sp_audit["below_30pct_cov80_ids"])
    test_cp_lt30 = [row for row in test_slices["test_cold_protein"] if row[1] in sp_lt30]
    test_cb_lt30 = [row for row in test_slices["test_cold_both"] if row[1] in sp_lt30]
    print(
        f"Test-kinase BLOSUM62 audit vs Swiss-Prot ({sp_audit['tool']}): "
        f"{sp_audit['count_below_30pct_cov80']}/{sp_audit['queries']} <30% cov80 "
        f"({len(test_cp_lt30)} cold-prot pairs, {len(test_cb_lt30)} cold-both pairs) in {sp_audit['seconds']:.1f}s",
        flush=True,
    )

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
        if test_cp_lt30:
            out["test_cold_protein_sp_lt30"] = evaluate_dti_slice(model, test_cp_lt30, prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
        if test_cb_lt30:
            out["test_cold_both_sp_lt30"] = evaluate_dti_slice(model, test_cb_lt30, prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
        return out

    # 1. Train & validate all 3 Leap 5 arms across 3 paired seeds (validation-only selection!), then unlock test ONCE!
    runs = []
    for arm in LEAP5_ARMS:
        routing = "heuristic_5x_1x" if arm == "pretrained_heuristic_5x_1x" else "adaptive_prot_1x_lig"
        load_router = arm != "pretrained_heuristic_5x_1x"
        ckpt_file = checkpoints[arm]
        src_state = torch.load(ckpt_file, map_location="cpu", weights_only=True)

        for seed in seeds:
            torch.manual_seed(seed)
            rng = random.Random(seed)
            model = HybridMammalHNet(vocab_size, 256, routing=routing, target_prot_ratio=5.0).to(device)
            loaded_keys = model.load_swissprot_backbone(src_state, load_router=load_router)
            params = sum(p.numel() for p in model.parameters())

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
            best_val_record = None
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
                        best_val_record = rec
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    print(
                        f"arm={arm} s={seed} ep={epoch:2d} t={train_seconds:5.1f}s "
                        f"VAL(d/p/b)={cd['rmse']:.4f}/{cp['rmse']:.4f}/{cb['rmse']:.4f} (mean={mean_rmse:.4f}) "
                        f"comp(p/l)={cd['protein_compression']:.2f}x/{cd['ligand_compression']:.2f}x",
                        flush=True,
                    )

            # Model selection is now FROZEN. Load validation-selected best checkpoint and unlock test ONCE!
            model.load_state_dict(best_state, strict=True)
            locked_test = eval_locked_test(model)
            val_pocket = (audit_kinase_pocket_resolution(
                model, splits["val_cold_protein"] + splits["val_cold_both"],
                prot_enc, lig_enc, val_kinase_features["entries"], device,
            ) if val_kinase_features and val_kinase_features.get("entries") else None)
            test_pocket = (audit_kinase_pocket_resolution(
                model, test_slices["test_cold_protein"] + test_slices["test_cold_both"],
                prot_enc, lig_enc, test_kinase_features["entries"], device,
            ) if test_kinase_features and test_kinase_features.get("entries") else None)
            print(
                f"  -> LOCKED TEST {arm} s={seed}: mean={locked_test['test_mean_cold_rmse']:.4f} "
                f"(d={locked_test['test_cold_drug']['rmse']:.4f}, p={locked_test['test_cold_protein']['rmse']:.4f}, "
                f"b={locked_test['test_cold_both']['rmse']:.4f})",
                flush=True,
            )

            peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
            saved_path = None
            if ckpt_root is not None and seed == seeds[0]:
                ckpt = ckpt_root / f"leap5-{arm}-seed{seed}-best.pt"
                tmp = ckpt.with_suffix(".pt.tmp")
                torch.save(best_state, tmp)
                tmp.replace(ckpt)
                saved_path = str(ckpt)
                if checkpoint_commit is not None:
                    checkpoint_commit()

            runs.append(dict(
                arm=arm, seed=seed, source_checkpoint=str(ckpt_file), loaded_tensor_count=len(loaded_keys),
                parameters=params, peak_cuda_bytes=peak, total_train_seconds=train_seconds,
                best_val=best_val_record, locked_test=locked_test,
                val_pocket_audit=val_pocket, test_pocket_audit=test_pocket,
                history=history, checkpoint=saved_path,
            ))
            del model, optimizer, scheduler, best_state
            if device == "cuda":
                torch.cuda.empty_cache()

    # 2. Also evaluate Leap 3's frozen from-scratch checkpoints on the EXACT SAME locked test slices (zero retraining!).
    leap3_locked_test = {}
    if leap3_dir is not None:
        l3_root = Path(leap3_dir)
        for l3_arm in ("uncompressed_mammal", "fixed_uniform_5x", "heuristic_split_5x_1x", "adaptive_mammal_hnet"):
            p = l3_root / f"leap3-{l3_arm}-seed19-best.pt"
            if not p.is_file():
                continue
            m3 = MiniMammalHNet(vocab_size, 256, arm=l3_arm).to(device)
            m3.load_state_dict(torch.load(p, map_location="cpu", weights_only=True), strict=True)
            leap3_locked_test[l3_arm] = eval_locked_test(m3)
            print(
                f"  -> LOCKED TEST Leap3 {l3_arm} (s19): mean={leap3_locked_test[l3_arm]['test_mean_cold_rmse']:.4f} "
                f"(d={leap3_locked_test[l3_arm]['test_cold_drug']['rmse']:.4f}, "
                f"p={leap3_locked_test[l3_arm]['test_cold_protein']['rmse']:.4f}, "
                f"b={leap3_locked_test[l3_arm]['test_cold_both']['rmse']:.4f})",
                flush=True,
            )
            del m3
            if device == "cuda":
                torch.cuda.empty_cache()

    # Aggregate 3-seed validation & locked test summaries.
    summary = {}
    for arm in LEAP5_ARMS:
        arm_runs = [r for r in runs if r["arm"] == arm]
        def agg(fn):
            vals = [fn(r) for r in arm_runs]
            m = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
            return dict(mean=m, sd=sd, values=vals)
        summary[arm] = dict(
            val_mean_cold_rmse=agg(lambda r: r["best_val"]["mean_cold_rmse"]),
            val_cold_drug_rmse=agg(lambda r: r["best_val"]["val_cold_drug"]["rmse"]),
            val_cold_prot_rmse=agg(lambda r: r["best_val"]["val_cold_protein"]["rmse"]),
            val_cold_both_rmse=agg(lambda r: r["best_val"]["val_cold_both"]["rmse"]),
            test_mean_cold_rmse=agg(lambda r: r["locked_test"]["test_mean_cold_rmse"]),
            test_cold_drug_rmse=agg(lambda r: r["locked_test"]["test_cold_drug"]["rmse"]),
            test_cold_drug_ci=agg(lambda r: r["locked_test"]["test_cold_drug"]["ci"]),
            test_cold_prot_rmse=agg(lambda r: r["locked_test"]["test_cold_protein"]["rmse"]),
            test_cold_prot_ci=agg(lambda r: r["locked_test"]["test_cold_protein"]["ci"]),
            test_cold_both_rmse=agg(lambda r: r["locked_test"]["test_cold_both"]["rmse"]),
            test_cold_both_ci=agg(lambda r: r["locked_test"]["test_cold_both"]["ci"]),
            test_all_reserved_rmse=agg(lambda r: r["locked_test"]["test_all_reserved"]["rmse"]),
            prot_compression=agg(lambda r: r["locked_test"]["test_cold_drug"]["protein_compression"]),
            lig_compression=agg(lambda r: r["locked_test"]["test_cold_drug"]["ligand_compression"]),
            train_seconds=agg(lambda r: r["total_train_seconds"]),
        )
        if all("test_cold_protein_sp_lt30" in r["locked_test"] for r in arm_runs):
            summary[arm]["test_cold_prot_sp_lt30_rmse"] = agg(lambda r: r["locked_test"]["test_cold_protein_sp_lt30"]["rmse"])

    return dict(
        experiment="leap5-hybrid-5x-prot-1x-lig-kiba-3seed-locked-test",
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        seeds=list(seeds),
        epochs=epochs,
        batch_size=batch_size,
        meta=meta,
        test_homology_vs_swissprot=sp_audit,
        test_homology_vs_kiba_train=kiba_tr_audit,
        summary=summary,
        leap3_locked_test=leap3_locked_test,
        runs=runs,
        test_unlocked_once=True,
    )


def preflight():
    """Verify exact 1.00x ligand lock, ~5x protein router gradients, homology audit, and locked test eval on CPU."""
    torch.set_num_threads(2)
    rng = random.Random(19)
    smiles_pool = [
        "CC1=CC=C(C=C1)NC(=O)C2=CC=C(C=C2)Cl",
        "COC1=CC=C(C=C1)C2=NC(=NO2)C3=CC=CC=C3Br",
        "C1CCN(CC1)C(=O)C2=CC=C(S2)[nH]c3ccccc3",
        "CN1CCN(CC1)C2=CC=C(C=C2)NC3=NC=CC=N3",
    ]
    ligands = {f"D{i}": smiles_pool[i % len(smiles_pool)] + ("C" * (i % 4)) for i in range(20)}
    proteins = {f"P{i}": "".join(rng.choices(YEAST_ALPHABET, k=80 + (i % 5) * 12)) for i in range(20)}
    pairs = [[d, p, 10.0 + rng.uniform(-1.0, 1.0)] for d in ligands for p in proteins if rng.random() < 0.65]
    kiba = dict(dataset="SYN", max_prot_len=1024, max_lig_len=128, ligands=ligands, proteins=proteins, pairs=pairs)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpts = {}
        for arm in LEAP5_ARMS:
            src = Leap1ProteinEncoder(256, use_ngrams=False, arm="fixed_ms_plain" if "heuristic" in arm else "adaptive_hnet_v2")
            p = tmp_path / f"{arm}.pt"
            torch.save(src.state_dict(), p)
            ckpts[arm] = p

        # Verify exact 1.00x ligand compression + nonzero router gradients on adaptive_prot_1x_lig.
        splits, test_slices, test_pids, _, vocab, meta = build_full_kiba_splits(kiba, seed=19)
        prot_enc, lig_enc = encode_entities(kiba, vocab)
        m = HybridMammalHNet(meta["total_vocab_size"], 256, routing="adaptive_prot_1x_lig", target_prot_ratio=5.0)
        tokens, mods, plens, llens, ys = collate_dti(splits["train"][:4], prot_enc, lig_enc, "cpu")
        pred, aux, st = m(tokens, mods, plens, llens, return_stats=True)
        assert st["lig_chunks"] == st["lig_tokens"], f"Ligand must stay exact 1.0x: {st}"
        (F.mse_loss(pred, ys) + aux).backward()
        assert m.q_proj.weight.grad is not None and m.q_proj.weight.grad.abs().sum().item() > 0

        # Save a synthetic Leap 3 checkpoint to verify locked test compatibility.
        l3_dir = tmp_path / "l3"
        l3_dir.mkdir()
        torch.save(MiniMammalHNet(meta["total_vocab_size"], 256, arm="uncompressed_mammal").state_dict(),
                   l3_dir / "leap3-uncompressed_mammal-seed19-best.pt")

        kin_feats = dict(entries={
            pid: dict(length=len(proteins[pid]), site_positions=[20, 21, 22],
                      domain_positions=list(range(15, 60)), helix_positions=list(range(18, 30)),
                      strand_positions=list(range(40, 48)))
            for pid in proteins
        })
        out = run_leap5(
            kiba, ckpts, "cpu", seeds=(19,), epochs=2, batch_size=16, eval_every=2,
            swissprot_train_seqs=[proteins["P0"]], val_kinase_features=kin_feats,
            test_kinase_features=kin_feats, leap3_dir=l3_dir, checkpoint_dir=tmp_path / "out",
        )
        assert len(out["runs"]) == 3
        assert "uncompressed_mammal" in out["leap3_locked_test"]
        for r in out["runs"]:
            assert abs(r["locked_test"]["test_cold_drug"]["ligand_compression"] - 1.0) < 1e-6
            assert r["test_pocket_audit"]["annotated_kinases"] > 0
    print("Leap 5 synthetic CPU preflight passed (exact 1.0x ligand lock, router grads, homology audit, locked test).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.parse_args()
    preflight()
