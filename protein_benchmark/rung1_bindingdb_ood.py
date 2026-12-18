"""Rung 1 (A): Paper-Lock BindingDB Kd — Fixed cov80/UniProt Non-Kinase Filter, 3-Seed Baselines & OOD-Safe Transfer.

Eliminates every Leap 6 reviewer caveat:
  1. Fixes the overly strict 1/163 non-kinase filter using BOTH repo-standard BLOSUM62 cov80 (<30% identity
     at >=80% shorter-sequence coverage vs KIBA's 229 kinases) AND UniProt protein family/domain annotation.
  2. Runs symmetric 3-seed baselines (seeds 19, 29, 31) for uncompressed_mammal and fixed_uniform_5x.
  3. Diagnoses & addresses the Leap 6 Seed 31 spike (12-ep overfit / eval_every=2) and <30% OOD gap via
     strictly validation-first OOD-safe transfer selection (6-8 ep cosine, eval_every=1, lower backbone LR,
     L2-SP Swiss-Prot anchor, EMA weight averaging, and mild router entropy regularization).
  4. Exposes clean reusable hooks in ModularMammalHNet for Rung 2 (test-time bias dial + router probs)
     and Rung 3 (extra_router_logits for drug-conditioned cross-modal routing).
"""

import argparse
import copy
import json
import math
from pathlib import Path
import random
import tempfile
from time import perf_counter
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import torch
from torch import nn
from torch.nn import functional as F

from protein_benchmark.leap1_run import Leap1ProteinEncoder, MultiScaleLocalEncoder, enforce_max_span_vectorized
from protein_benchmark.leap3_mammal_dti import (
    AA_OFFSET,
    PAD_ID,
    MiniMammalHNet,
    collate_dti,
    encode_entities,
    evaluate_dti_slice,
)
from protein_benchmark.leap4_mammal_transfer import audit_kinase_pocket_resolution
from protein_benchmark.leap6_bindingdb_generalization import (
    build_bindingdb_splits,
    parallel_blosum62_audit,
)
from protein_benchmark.probe_20k import FEATURE_TYPES
from protein_benchmark.scale_run import YEAST_ALPHABET, sinusoid

RUNG1_SEEDS = (19, 29, 31)

# Three validation-screened OOD-safe transfer recipes (selected strictly on BindingDB validation).
OOD_RECIPES = {
    "gentle_l2sp_ema": dict(
        epochs=6, pretrained_lr=5e-5, fresh_lr=4e-4, router_lr=1.5e-3,
        l2sp_weight=0.01, ema_decay=0.985, router_entropy_weight=0.015,
        local_drop=0.15, head_drop=0.20,
    ),
    "gentle_ema_no_l2sp": dict(
        epochs=6, pretrained_lr=5e-5, fresh_lr=4e-4, router_lr=1.5e-3,
        l2sp_weight=0.0, ema_decay=0.985, router_entropy_weight=0.015,
        local_drop=0.15, head_drop=0.20,
    ),
    "strong_l2sp_ep8": dict(
        epochs=8, pretrained_lr=8e-5, fresh_lr=4e-4, router_lr=1.5e-3,
        l2sp_weight=0.05, ema_decay=0.990, router_entropy_weight=0.025,
        local_drop=0.15, head_drop=0.20,
    ),
}


class ModularMammalHNet(nn.Module):
    """Unified [PROTEIN] <SEP> [LIGAND] H-Net with clean hooks for Rung 2 (dial/probs) & Rung 3 (drug cue).

    Hooks:
      - `router_bias_shift` (float): inference-time compression dial (2x..10x) without retraining.
      - `max_block_override` (int | None): override anti-starvation block window for extreme compression dials.
      - `extra_router_logits` (Tensor | None, shape [B, L-1]): additive cross-modal bias (Rung 3 drug cue).
      - `return_router_probs` (bool): returns residue-level boundary probs p_full & per-residue span lengths.
    """

    def __init__(self, vocab_size, width=256, *, routing="adaptive_prot_1x_lig", target_prot_ratio=5.0,
                 max_block=8, local_drop=0.15, head_drop=0.20, router_entropy_weight=0.015):
        super().__init__()
        self.width = width
        self.routing = routing  # "heuristic_5x_1x" or "adaptive_prot_1x_lig"
        self.target_prot_ratio = target_prot_ratio
        self.max_block = max_block
        self.router_entropy_weight = router_entropy_weight

        self.embed = nn.Embedding(vocab_size, width, padding_idx=PAD_ID)
        self.mod_embed = nn.Embedding(4, width, padding_idx=3)
        self.local_enc = MultiScaleLocalEncoder(width)
        self.local_drop = nn.Dropout(local_drop)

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
            nn.Dropout(head_drop),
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

    def forward(self, tokens, mod_ids, prot_lens, lig_lens, *,
                return_stats=False, return_spans=False, return_router_probs=False,
                router_bias_shift=0.0, max_block_override=None, extra_router_logits=None):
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
        eff_block = max_block_override if max_block_override is not None else self.max_block

        if self.routing == "heuristic_5x_1x":
            b = self._heuristic_boundaries(prot_lens, lig_lens, seqlen, dev)
        elif self.routing == "adaptive_prot_1x_lig":
            q = self.q_proj(local[:, 1:]).float()
            k = self.k_proj(local[:, :-1]).float()
            cos = F.cosine_similarity(q, k, dim=-1)
            logits_b = (
                self.router_scale.float().clamp(0.25, 10.0) * (1.0 - cos)
                + self.router_bias.float()
                + float(router_bias_shift)
            )
            if extra_router_logits is not None:
                logits_b = logits_b + extra_router_logits.float()
            p_int = torch.sigmoid(logits_b)
            p_full = F.pad(p_int, (1, 0), value=1.0).masked_fill(pad_mask, 0.0)

            forced = ((pos_idx.unsqueeze(0) == 0) | (mod_ids == 1) | is_lig) & valid_pos
            raw_prot_b = ((p_full >= 0.5) & is_prot).float()
            raw_prot_b[:, 0] = 1.0
            prot_b = enforce_max_span_vectorized(raw_prot_b, p_full, is_prot, block=eff_block)
            b = torch.where(forced, torch.ones_like(prot_b), prot_b).masked_fill(pad_mask, 0.0)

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
                # Mild entropy floor prevents overconfident step-function saturation on seen families (OOD-safe).
                pr = p_full[routable].clamp(1e-5, 1.0 - 1e-5)
                ent = -(pr * pr.log() + (1.0 - pr) * (1.0 - pr).log()).mean()
                aux_loss = 0.15 * ratio_loss - self.router_entropy_weight * ent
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

        if return_router_probs:
            span_lens = span_lens_flat.long().view(bsz, max_chunks)
            prot_spans = [span_lens[r][prot_mask[r]].cpu().tolist() for r in range(bsz)]
            lig_spans = [span_lens[r][lig_mask[r]].cpu().tolist() for r in range(bsz)]
            p_out = [p_full[r, :prot_lens[r]].detach().cpu().tolist() for r in range(bsz)] if p_full is not None else None
            return pred, aux_loss, prot_spans, lig_spans, p_out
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


def fetch_bindingdb_target_annotations_rich(target_dict, cache_path="/data/bindingdb-test-target-features-v2.json", commit=None):
    """Fetch UniProt annotations INCLUDING `protein_families` and domain descriptions for accurate non-kinase tagging."""
    path = Path(cache_path)
    if path.exists():
        print(f"Reusing rich UniProt target annotation cache: {path}", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))

    base_map = {}
    for pid in sorted(target_dict):
        base = pid.split("-")[0].split(".")[0].strip()
        base_map.setdefault(base, []).append(pid)

    bases = sorted(base_map)
    entries = {}
    release = None
    fields = "accession,sequence,protein_families,ft_helix,ft_strand,ft_domain,ft_act_site,ft_binding"
    for off in range(0, len(bases), 40):
        batch = bases[off:off + 40]
        url = "https://rest.uniprot.org/uniprotkb/search?" + urlencode({
            "query": "(" + " OR ".join("accession:" + a for a in batch) + ")",
            "fields": fields,
            "format": "json",
            "size": len(batch),
        })
        try:
            with urlopen(Request(url, headers={"Accept": "application/json",
                                               "User-Agent": "hnet-mammal-rung1/1"}), timeout=30) as resp:
                release = resp.headers.get("X-UniProt-Release")
                results = json.load(resp).get("results", [])
        except Exception as exc:
            print(f"Warning: UniProt fetch batch failed ({exc})", flush=True)
            continue
        for item in results:
            acc = item["primaryAccession"]
            up_seq = item["sequence"]["value"]
            # Extract UniProt family text from comments (type == "SIMILARITY") & domain descriptions.
            fam_texts = []
            for c in item.get("comments", []):
                if c.get("commentType") == "SIMILARITY":
                    for t in c.get("texts", []):
                        if t.get("value"):
                            fam_texts.append(t["value"])
            feats = [f for f in item.get("features", []) if f["type"] in FEATURE_TYPES]
            dom_descs = [f.get("description", "") for f in feats if f["type"] == "Domain"]
            fam_str = " | ".join(fam_texts)
            is_uniprot_kinase = (
                "kinase" in fam_str.lower()
                or any("kinase" in d.lower() for d in dom_descs)
            )
            for pid in base_map.get(acc, ()):
                bdb_seq = target_dict[pid]
                if not up_seq.startswith(bdb_seq):
                    continue
                L = len(bdb_seq)
                site_mask = [False] * L
                domain_mask = [False] * L
                helix_mask = [False] * L
                strand_mask = [False] * L
                for f in feats:
                    loc = f["location"]
                    st, en = loc["start"], loc["end"]
                    if st.get("modifier", "EXACT") != "EXACT" or en.get("modifier", "EXACT") != "EXACT":
                        continue
                    a, b = st.get("value"), en.get("value")
                    if not isinstance(a, int) or not isinstance(b, int) or a > L:
                        continue
                    a0, b0 = max(0, a - 1), min(L, b)
                    kind = f["type"]
                    if kind in ("Active site", "Binding site"):
                        for idx in range(a0, b0):
                            site_mask[idx] = True
                    elif kind == "Domain":
                        for idx in range(a0, b0):
                            domain_mask[idx] = True
                    elif kind == "Helix":
                        for idx in range(a0, b0):
                            helix_mask[idx] = True
                    elif kind in ("Beta strand", "Strand"):
                        for idx in range(a0, b0):
                            strand_mask[idx] = True
                entries[pid] = dict(
                    length=L,
                    protein_family=fam_str,
                    domain_descriptions=dom_descs,
                    is_uniprot_kinase=is_uniprot_kinase,
                    site_positions=[i for i, v in enumerate(site_mask) if v],
                    domain_positions=[i for i, v in enumerate(domain_mask) if v],
                    helix_positions=[i for i, v in enumerate(helix_mask) if v],
                    strand_positions=[i for i, v in enumerate(strand_mask) if v],
                )
    payload = dict(
        release=release,
        matched_targets=len(entries),
        total_targets=len(target_dict),
        uniprot_non_kinase_count=sum(1 for v in entries.values() if not v["is_uniprot_kinase"]),
        uniprot_kinase_count=sum(1 for v in entries.values() if v["is_uniprot_kinase"]),
        entries=entries,
    )
    if entries:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
        tmp.replace(path)
        if commit is not None:
            commit()
    print(
        f"Rich UniProt target annotations: {len(entries)}/{len(target_dict)} matched "
        f"(non-kinase={payload['uniprot_non_kinase_count']}, kinase={payload['uniprot_kinase_count']})",
        flush=True,
    )
    return payload


def cached_bindingdb_homology_audit(val_prot_dict, test_prot_dict, sp_train_seqs, kiba_kinase_seqs,
                                    cache_path="/data/bindingdb-kd-homology-audit-v1.json", commit=None):
    """Run & cache repo-standard BLOSUM62 cov80 audits for both val (OOD tuning) and test (locked eval)."""
    path = Path(cache_path)
    if path.exists():
        print(f"Reusing BindingDB homology audit cache: {path}", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))

    val_sp = parallel_blosum62_audit(val_prot_dict, sp_train_seqs, workers=4)
    test_sp = parallel_blosum62_audit(test_prot_dict, sp_train_seqs, workers=4)
    test_kin = parallel_blosum62_audit(test_prot_dict, kiba_kinase_seqs, workers=4)
    payload = dict(val_vs_swissprot=val_sp, test_vs_swissprot=test_sp, test_vs_kiba_kinases=test_kin)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)
    if commit is not None:
        commit()
    return payload


def _update_ema(ema_state, model, decay):
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                ema_state[k].copy_(v.detach())


def run_rung1(bdb, checkpoints, device, *, seeds=RUNG1_SEEDS, batch_size=64,
              homology_audit=None, rich_test_annotations=None,
              checkpoint_dir=None, checkpoint_commit=None,
              scratch_epochs=8, recipes_override=None):
    splits, test_slices, test_pids, val_pids, train_pids, vocab, meta = build_bindingdb_splits(bdb, seed=19)
    prot_enc, lig_enc = encode_entities(bdb, vocab)
    y_mean, y_std = meta["train_y_mean"], meta["train_y_std"]
    vocab_size = meta["total_vocab_size"]
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)

    # Extract strictly-audited validation & test strata using repo-standard cov80 BLOSUM62 + UniProt families.
    val_sp_lt30_ids = set(homology_audit["val_vs_swissprot"]["below_30pct_cov80_ids"])
    test_sp_lt30_ids = set(homology_audit["test_vs_swissprot"]["below_30pct_cov80_ids"])
    test_cov80_nk_ids = set(homology_audit["test_vs_kiba_kinases"]["below_30pct_cov80_ids"])

    uniprot_entries = (rich_test_annotations or {}).get("entries", {})
    test_uniprot_nk_ids = {pid for pid, info in uniprot_entries.items() if not info.get("is_uniprot_kinase", False)}
    test_strict_nk_ids = test_cov80_nk_ids & test_uniprot_nk_ids if test_uniprot_nk_ids else test_cov80_nk_ids
    test_nk_sp30_ids = test_strict_nk_ids & test_sp_lt30_ids

    val_cp_sp30 = [row for row in splits["val_cold_protein"] if row[1] in val_sp_lt30_ids]
    test_cp_cov80_nk = [row for row in test_slices["test_cold_protein"] if row[1] in test_cov80_nk_ids]
    test_cp_strict_nk = [row for row in test_slices["test_cold_protein"] if row[1] in test_strict_nk_ids]
    test_cb_strict_nk = [row for row in test_slices["test_cold_both"] if row[1] in test_strict_nk_ids]
    test_cp_sp30 = [row for row in test_slices["test_cold_protein"] if row[1] in test_sp_lt30_ids]
    test_cp_nk_sp30 = [row for row in test_slices["test_cold_protein"] if row[1] in test_nk_sp30_ids]

    fam_counts = {}
    for pid in test_strict_nk_ids:
        fam = uniprot_entries.get(pid, {}).get("protein_family", "").strip() or "(unannotated)"
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
    top_nk_families = sorted(fam_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:12]

    strata_summary = dict(
        val_targets_total=len(val_pids),
        val_targets_sp_lt30_cov80=len(val_sp_lt30_ids),
        val_pairs_cp_sp_lt30=len(val_cp_sp30),
        test_targets_total=len(test_pids),
        test_targets_cov80_non_kinase=len(test_cov80_nk_ids),
        test_targets_uniprot_non_kinase=len(test_uniprot_nk_ids),
        test_targets_strict_non_kinase=len(test_strict_nk_ids),
        test_targets_sp_lt30_cov80=len(test_sp_lt30_ids),
        test_targets_strict_nk_and_sp_lt30=len(test_nk_sp30_ids),
        test_pairs_cp_cov80_nk=len(test_cp_cov80_nk),
        test_pairs_cp_strict_nk=len(test_cp_strict_nk),
        test_pairs_cb_strict_nk=len(test_cb_strict_nk),
        test_pairs_cp_sp_lt30=len(test_cp_sp30),
        test_pairs_cp_strict_nk_sp_lt30=len(test_cp_nk_sp30),
        top_strict_non_kinase_families=top_nk_families,
        tool=homology_audit["test_vs_swissprot"]["tool"],
    )
    print("Rung 1 BindingDB strata summary:", json.dumps(strata_summary), flush=True)

    strict_nk_entries = {pid: v for pid, v in uniprot_entries.items() if pid in test_strict_nk_ids}

    def eval_val(model):
        cd = evaluate_dti_slice(model, splits["val_cold_drug"], prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
        cp = evaluate_dti_slice(model, splits["val_cold_protein"], prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
        cb = evaluate_dti_slice(model, splits["val_cold_both"], prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
        mean_rmse = (cd["rmse"] + cp["rmse"] + cb["rmse"]) / 3.0
        rec = dict(mean_cold_rmse=mean_rmse, val_cold_drug=cd, val_cold_protein=cp, val_cold_both=cb)
        if val_cp_sp30:
            v30 = evaluate_dti_slice(model, val_cp_sp30, prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
            rec["val_cold_protein_sp_lt30"] = v30
            rec["val_ood_selection_score"] = 0.5 * mean_rmse + 0.5 * v30["rmse"]
        else:
            rec["val_ood_selection_score"] = mean_rmse
        return rec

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
        for name, sl in (
            ("test_cp_cov80_non_kinase", test_cp_cov80_nk),
            ("test_cp_strict_non_kinase", test_cp_strict_nk),
            ("test_cb_strict_non_kinase", test_cb_strict_nk),
            ("test_cp_sp_lt30", test_cp_sp30),
            ("test_cp_strict_nk_sp_lt30", test_cp_nk_sp30),
        ):
            if sl:
                out[name] = evaluate_dti_slice(model, sl, prot_enc, lig_enc, y_mean, y_std, device, batch_size=64)
        return out

    def train_pretrained(arm, seed, recipe, *, evaluate_test=True, save_ckpt=True):
        torch.manual_seed(seed)
        rng = random.Random(seed)
        routing = "heuristic_5x_1x" if "heuristic" in arm else "adaptive_prot_1x_lig"
        load_router = routing != "heuristic_5x_1x"
        model = ModularMammalHNet(
            vocab_size, 256, routing=routing, target_prot_ratio=5.0,
            local_drop=recipe["local_drop"], head_drop=recipe["head_drop"],
            router_entropy_weight=recipe["router_entropy_weight"],
        ).to(device)
        src_state = torch.load(checkpoints[arm], map_location="cpu", weights_only=True)
        loaded = model.load_swissprot_backbone(src_state, load_router=load_router)

        # Snapshot initial pretrained tensors on GPU for L2-SP anchor regularization.
        pre_prefixes = ("local_enc.", "pool_score.", "deep.", "deep_norm.", "q_proj.", "k_proj.")
        anchor = {}
        router_scalars, pretrained_params, fresh_params = [], [], []
        for name, p in model.named_parameters():
            if name in ("router_bias", "router_scale"):
                router_scalars.append(p)
            elif name.startswith(pre_prefixes):
                pretrained_params.append(p)
                if recipe["l2sp_weight"] > 0:
                    anchor[name] = p.detach().clone()
            else:
                fresh_params.append(p)

        optimizer = torch.optim.AdamW([
            {"params": pretrained_params, "lr": recipe["pretrained_lr"], "weight_decay": 0.01},
            {"params": fresh_params, "lr": recipe["fresh_lr"], "weight_decay": 0.01},
            {"params": router_scalars, "lr": recipe["router_lr"], "weight_decay": 0.0},
        ])
        epochs = recipe["epochs"]
        steps_per_epoch = max(1, math.ceil(len(splits["train"]) / batch_size))
        total_steps = epochs * steps_per_epoch
        warmup = min(max(1, steps_per_epoch // 2), total_steps)

        def lr_scale(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
        ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()} if recipe["ema_decay"] > 0 else None
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        train_seconds = 0.0
        history = []
        best_val_score = float("inf")
        best_val_rec = None
        best_state = None
        best_used_ema = False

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
                    if anchor:
                        l2sp = sum((p.float() - anchor[n].float()).pow(2).mean() for n, p in model.named_parameters() if n in anchor)
                        loss = loss + recipe["l2sp_weight"] * l2sp
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                if ema_state is not None:
                    _update_ema(ema_state, model, recipe["ema_decay"])
                ep_loss += float(mse_loss.detach().item())
                n_b += 1
            if device == "cuda":
                torch.cuda.synchronize()
            train_seconds += perf_counter() - t0

            # Evaluate BOTH raw weights and EMA weights every epoch strictly on validation; pick better on val!
            raw_val = eval_val(model)
            chosen_val = raw_val
            used_ema = False
            if ema_state is not None:
                raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state, strict=True)
                ema_val = eval_val(model)
                if ema_val["mean_cold_rmse"] <= raw_val["mean_cold_rmse"]:
                    chosen_val = ema_val
                    used_ema = True
                model.load_state_dict(raw_backup, strict=True)

            rec = dict(
                epoch=epoch, train_seconds=train_seconds, train_norm_mse=ep_loss / max(1, n_b),
                used_ema=used_ema, **chosen_val,
            )
            history.append(rec)
            # Standard per-arm checkpoint selection strictly on validation mean_cold_rmse.
            if chosen_val["mean_cold_rmse"] < best_val_score:
                best_val_score = chosen_val["mean_cold_rmse"]
                best_val_rec = rec
                best_used_ema = used_ema
                src_best = ema_state if used_ema else model.state_dict()
                best_state = {k: v.detach().cpu().clone() for k, v in src_best.items()}
            sp30_v = chosen_val.get("val_cold_protein_sp_lt30", {}).get("rmse")
            print(
                f"arm={arm} s={seed} ep={epoch}/{epochs} ({'EMA' if used_ema else 'RAW'}) t={train_seconds:5.1f}s "
                f"VAL mean={chosen_val['mean_cold_rmse']:.4f} "
                f"(d={chosen_val['val_cold_drug']['rmse']:.4f} p={chosen_val['val_cold_protein']['rmse']:.4f} "
                f"b={chosen_val['val_cold_both']['rmse']:.4f} sp30={sp30_v})",
                flush=True,
            )

        peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
        locked_test = None
        nk_pocket = None
        saved_path = None
        if evaluate_test:
            model.load_state_dict(best_state, strict=True)
            locked_test = eval_locked_test(model)
            if strict_nk_entries:
                nk_pocket = audit_kinase_pocket_resolution(
                    model, test_slices["test_cold_protein"] + test_slices["test_cold_both"],
                    prot_enc, lig_enc, strict_nk_entries, device,
                )
            print(
                f"  -> LOCKED TEST {arm} s={seed}: mean={locked_test['test_mean_cold_rmse']:.4f} "
                f"(d={locked_test['test_cold_drug']['rmse']:.4f} p={locked_test['test_cold_protein']['rmse']:.4f} "
                f"b={locked_test['test_cold_both']['rmse']:.4f}) | "
                f"strictNK={locked_test.get('test_cp_strict_non_kinase', {}).get('rmse')} | "
                f"SP<30={locked_test.get('test_cp_sp_lt30', {}).get('rmse')}",
                flush=True,
            )
        if save_ckpt and ckpt_root is not None:
            ckpt = ckpt_root / f"rung1-{arm}-seed{seed}-best.pt"
            tmp = ckpt.with_suffix(".pt.tmp")
            torch.save(best_state, tmp)
            tmp.replace(ckpt)
            saved_path = str(ckpt)
            if checkpoint_commit is not None:
                checkpoint_commit()

        out_rec = dict(
            arm=arm, seed=seed, is_scratch=False, recipe=recipe, loaded_tensor_count=len(loaded),
            parameters=sum(p.numel() for p in model.parameters()), peak_cuda_bytes=peak,
            total_train_seconds=train_seconds, best_used_ema=best_used_ema,
            best_val=best_val_rec, locked_test=locked_test, strict_non_kinase_pocket_audit=nk_pocket,
            history=history, checkpoint=saved_path,
        )
        del model, optimizer, scheduler, best_state, ema_state, anchor
        if device == "cuda":
            torch.cuda.empty_cache()
        return out_rec

    def train_scratch(arm, seed):
        torch.manual_seed(seed)
        rng = random.Random(seed)
        model = MiniMammalHNet(vocab_size, 256, arm=arm).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.01)
        steps_per_epoch = max(1, math.ceil(len(splits["train"]) / batch_size))
        total_steps = scratch_epochs * steps_per_epoch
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
        best_val_score = float("inf")
        best_val_rec = None
        best_state = None
        for epoch in range(1, scratch_epochs + 1):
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
            v = eval_val(model)
            rec = dict(epoch=epoch, train_seconds=train_seconds, train_norm_mse=ep_loss / max(1, n_b), **v)
            history.append(rec)
            if v["mean_cold_rmse"] < best_val_score:
                best_val_score = v["mean_cold_rmse"]
                best_val_rec = rec
                best_state = {k: v_t.detach().cpu().clone() for k, v_t in model.state_dict().items()}
            print(
                f"arm={arm} s={seed} ep={epoch}/{scratch_epochs} t={train_seconds:5.1f}s "
                f"VAL mean={v['mean_cold_rmse']:.4f} (d={v['val_cold_drug']['rmse']:.4f} "
                f"p={v['val_cold_protein']['rmse']:.4f} b={v['val_cold_both']['rmse']:.4f})",
                flush=True,
            )

        model.load_state_dict(best_state, strict=True)
        locked_test = eval_locked_test(model)
        peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
        saved_path = None
        if ckpt_root is not None and seed == seeds[0]:
            ckpt = ckpt_root / f"rung1-{arm}-seed{seed}-best.pt"
            tmp = ckpt.with_suffix(".pt.tmp")
            torch.save(best_state, tmp)
            tmp.replace(ckpt)
            saved_path = str(ckpt)
            if checkpoint_commit is not None:
                checkpoint_commit()
        print(
            f"  -> LOCKED TEST {arm} s={seed}: mean={locked_test['test_mean_cold_rmse']:.4f} "
            f"(d={locked_test['test_cold_drug']['rmse']:.4f} p={locked_test['test_cold_protein']['rmse']:.4f} "
            f"b={locked_test['test_cold_both']['rmse']:.4f}) | SP<30={locked_test.get('test_cp_sp_lt30', {}).get('rmse')}",
            flush=True,
        )
        out_rec = dict(
            arm=arm, seed=seed, is_scratch=True, parameters=sum(p.numel() for p in model.parameters()),
            peak_cuda_bytes=peak, total_train_seconds=train_seconds,
            best_val=best_val_rec, locked_test=locked_test, history=history, checkpoint=saved_path,
        )
        del model, optimizer, scheduler, best_state
        if device == "cuda":
            torch.cuda.empty_cache()
        return out_rec

    # Phase 1: Validation-ONLY OOD-safe recipe screen on Seed 19 (NEVER touches test!).
    recipes_to_test = recipes_override or OOD_RECIPES
    val_screen = {}
    best_recipe_name = None
    best_screen_score = float("inf")
    print("=== Phase 1: Validation-Only OOD Transfer Recipe Screen (Seed 19) ===", flush=True)
    for rname, rcfg in recipes_to_test.items():
        res = train_pretrained("pretrained_guided_prot_1x_lig_ood", seeds[0], rcfg,
                               evaluate_test=False, save_ckpt=False)
        bv = res["best_val"]
        score = bv["val_ood_selection_score"]
        val_screen[rname] = dict(
            recipe=rcfg,
            best_epoch=bv["epoch"],
            best_used_ema=res["best_used_ema"],
            val_mean_cold_rmse=bv["mean_cold_rmse"],
            val_cold_prot_sp_lt30_rmse=bv.get("val_cold_protein_sp_lt30", {}).get("rmse"),
            val_ood_selection_score=score,
        )
        print(f"  Recipe {rname}: val_mean={bv['mean_cold_rmse']:.4f}, val_sp30={val_screen[rname]['val_cold_prot_sp_lt30_rmse']}, score={score:.4f}", flush=True)
        if score < best_screen_score:
            best_screen_score = score
            best_recipe_name = rname
    winning_recipe = recipes_to_test[best_recipe_name]
    print(f"=== Selected Winning OOD Recipe (Val-Only): {best_recipe_name} (score={best_screen_score:.4f}) ===", flush=True)

    # Phase 2: Full symmetric 3-seed benchmark across ALL 4 arms -> single locked test evaluation!
    runs = []
    for arm in ("uncompressed_mammal", "fixed_uniform_5x"):
        for seed in seeds:
            runs.append(train_scratch(arm, seed))
    for arm in ("pretrained_heuristic_5x_1x_ood", "pretrained_guided_prot_1x_lig_ood"):
        for seed in seeds:
            runs.append(train_pretrained(arm, seed, winning_recipe, evaluate_test=True, save_ckpt=True))

    # Aggregate 3-seed mean ± SD per arm.
    all_arms = ("uncompressed_mammal", "fixed_uniform_5x",
                "pretrained_heuristic_5x_1x_ood", "pretrained_guided_prot_1x_lig_ood")
    summary = {}
    for arm in all_arms:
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
        for subk in (
            "test_cp_cov80_non_kinase", "test_cp_strict_non_kinase",
            "test_cb_strict_non_kinase", "test_cp_sp_lt30", "test_cp_strict_nk_sp_lt30",
        ):
            if all(subk in r["locked_test"] for r in arm_runs):
                s[f"{subk}_rmse"] = agg(lambda r, k=subk: r["locked_test"][k]["rmse"])
                s[f"{subk}_ci"] = agg(lambda r, k=subk: r["locked_test"][k]["ci"])
        summary[arm] = s

    return dict(
        experiment="rung1-bindingdb-kd-cov80-nonkinase-3seed-ood-transfer",
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        seeds=list(seeds),
        batch_size=batch_size,
        meta=meta,
        strata_summary=strata_summary,
        val_recipe_screen=val_screen,
        selected_recipe_name=best_recipe_name,
        selected_recipe=winning_recipe,
        summary=summary,
        runs=runs,
        test_unlocked_once=True,
    )


def preflight():
    """Verify ModularMammalHNet hooks (dial, extra_router_logits, probs), L2-SP, EMA, cov80 strata on CPU."""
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

    splits, test_slices, test_pids, val_pids, _, vocab, meta = build_bindingdb_splits(bdb, seed=19)
    prot_enc, lig_enc = encode_entities(bdb, vocab)

    # Verify Rung 2 & Rung 3 hooks on ModularMammalHNet.
    torch.manual_seed(19)
    m = ModularMammalHNet(meta["total_vocab_size"], 64, routing="adaptive_prot_1x_lig")
    tokens, mods, plens, llens, _ = collate_dti(splits["train"][:4], prot_enc, lig_enc, "cpu")
    with torch.no_grad():
        _, _, ps_hi, ls_hi, probs = m(tokens, mods, plens, llens, return_router_probs=True, router_bias_shift=+2.0)
        _, _, ps_lo, ls_lo, _ = m(tokens, mods, plens, llens, return_router_probs=True, router_bias_shift=-2.0, max_block_override=16)
        assert sum(len(s) for s in ps_hi) > sum(len(s) for s in ps_lo), "Dial shift must control compression"
        assert all(all(x == 1 for x in s) for s in ls_hi) and all(all(x == 1 for x in s) for s in ls_lo)
        assert len(probs) == 4 and len(probs[0]) == int(plens[0].item())
        # Rung 3 hook: extra_router_logits shape [B, L-1]
        extra = torch.full((tokens.shape[0], tokens.shape[1] - 1), 1.5)
        _, _, ps_cue, _ = m(tokens, mods, plens, llens, return_spans=True, extra_router_logits=extra)
        assert sum(len(s) for s in ps_cue) > sum(len(s) for s in ps_lo)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpts = {}
        for arm in ("pretrained_heuristic_5x_1x_ood", "pretrained_guided_prot_1x_lig_ood"):
            src = Leap1ProteinEncoder(256, use_ngrams=False, arm="fixed_ms_plain" if "heuristic" in arm else "adaptive_hnet_v2")
            p = tmp_path / f"{arm}.pt"
            torch.save(src.state_dict(), p)
            ckpts[arm] = p

        val_dict = {pid: proteins[pid] for pid in val_pids}
        test_dict = {pid: proteins[pid] for pid in test_pids}
        hom = cached_bindingdb_homology_audit(
            val_dict, test_dict, [proteins["T0"]], [proteins["T1"]], cache_path=tmp_path / "hom.json"
        )
        rich = dict(entries={
            pid: dict(length=len(proteins[pid]), protein_family="Carbonic anhydrase family",
                      domain_descriptions=[], is_uniprot_kinase=False,
                      site_positions=[18, 19, 20], domain_positions=list(range(12, 60)),
                      helix_positions=list(range(15, 28)), strand_positions=list(range(35, 45)))
            for pid in test_pids
        })
        tiny_recipes = {
            "r1": dict(epochs=2, pretrained_lr=5e-5, fresh_lr=4e-4, router_lr=1.5e-3,
                       l2sp_weight=0.01, ema_decay=0.98, router_entropy_weight=0.015,
                       local_drop=0.15, head_drop=0.20),
            "r2": dict(epochs=2, pretrained_lr=5e-5, fresh_lr=4e-4, router_lr=1.5e-3,
                       l2sp_weight=0.0, ema_decay=0.98, router_entropy_weight=0.015,
                       local_drop=0.15, head_drop=0.20),
        }
        out = run_rung1(
            bdb, ckpts, "cpu", seeds=(19,), batch_size=16, homology_audit=hom,
            rich_test_annotations=rich, checkpoint_dir=tmp_path / "ckpts",
            scratch_epochs=2, recipes_override=tiny_recipes,
        )
        assert len(out["runs"]) == 4
        assert out["selected_recipe_name"] in tiny_recipes
        assert out["strata_summary"]["test_targets_strict_non_kinase"] > 0
        for r in out["runs"]:
            if not r["is_scratch"]:
                assert Path(r["checkpoint"]).is_file()
                assert r["strict_non_kinase_pocket_audit"]["annotated_kinases"] > 0
    print("Rung 1 synthetic CPU preflight passed (hooks, L2-SP, EMA, cov80/UniProt non-kinase, val-first selection).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.parse_args()
    preflight()
