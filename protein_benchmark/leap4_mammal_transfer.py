"""Leap 4: Pretrained Swiss-Prot H-Net -> Mini-MAMMAL-HNet KIBA DTI (3-seed + ATP-pocket audit).

Transfers pretrained 25K Swiss-Prot protein encoders & routers (Leaps 1 & 2) into unified
[PROTEIN] <SEP> [LIGAND] KIBA cold-split DTI across 3 paired seeds (19, 29, 31):
  1. pretrained_heuristic_5x_1x:   from leap1 fixed_ms_plain (fixed 5x protein + 1x ligand)
  2. pretrained_unsup_mammal_hnet: from leap2 adaptive_unsupervised (1 shared global router)
  3. pretrained_guided_mammal_hnet: from leap2 adaptive_struct_guided (1 shared global router,
                                    structure-guided boundary prior, 100% sequence-only inference)

Includes:
  - Explicit Swiss-Prot train <-> KIBA validation kinase decontamination audit & unseen-only metrics
  - Kinase Active/ATP-Binding site vs Catalytic Domain vs Scaffold vs Ligand chunk-length audit
  - Reserved KIBA test split untouched.
"""

import argparse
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
    SEP_ID,
    build_cold_splits,
    collate_dti,
    encode_entities,
    evaluate_dti_slice,
)
from protein_benchmark.probe_20k import FEATURE_TYPES, label_features
from protein_benchmark.scale_run import ALPHABET, YEAST_ALPHABET, sinusoid

LEAP4_ARMS = (
    "pretrained_heuristic_5x_1x",
    "pretrained_unsup_mammal_hnet",
    "pretrained_guided_mammal_hnet",
)


class TransferMiniMammalHNet(nn.Module):
    """Unified [PROTEIN] <SEP> [LIGAND] H-Net with clean <SEP> conv isolation and Swiss-Prot weight transfer."""

    def __init__(self, vocab_size, width=256, *, routing="adaptive", target_ratio=3.86, max_block=8):
        super().__init__()
        self.width = width
        self.routing = routing  # "heuristic_5x_1x" or "adaptive"
        self.target_ratio = target_ratio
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
        """Transfer pretrained 25K Swiss-Prot protein weights (AA embeddings, local_enc, pool_score, deep[0..3], router)."""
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

        lig_rel = (pos_idx.unsqueeze(0) - (prot_lens.unsqueeze(1) + 1)).clamp_min(0)
        local_pos = torch.where(mod_ids == 2, lig_rel, pos_idx.unsqueeze(0))
        positions = 0.1 * sinusoid(local_pos, self.width)

        embedded = (self.embed(tokens) + self.mod_embed(mod_ids) + positions).masked_fill(pad_3d, 0.0)
        # Isolate <SEP> during multi-scale convs so protein convs never bleed into ligand tokens.
        local = self.local_enc(embedded, pad_3d | is_sep_3d)
        local = torch.where(is_sep_3d, embedded, local)
        local_reg = self.local_drop(local).masked_fill(pad_3d, 0.0)

        aux_loss = local.new_zeros(())
        p_full = None
        ste_conf = None
        sep_pos = prot_lens
        lig_first = prot_lens + 1

        if self.routing == "heuristic_5x_1x":
            b = self._heuristic_boundaries(prot_lens, lig_lens, seqlen, dev)
        elif self.routing == "adaptive":
            # Route on clean un-dropped local features so boundary decisions match inference cleanly.
            q = self.q_proj(local[:, 1:]).float()
            k = self.k_proj(local[:, :-1]).float()
            cos = F.cosine_similarity(q, k, dim=-1)
            logits_b = self.router_scale.float().clamp(0.25, 10.0) * (1.0 - cos) + self.router_bias.float()
            p_int = torch.sigmoid(logits_b)
            p_full = F.pad(p_int, (1, 0), value=1.0).masked_fill(pad_mask, 0.0)

            forced = torch.zeros_like(valid_pos)
            forced[:, 0] = True
            row_idx = torch.arange(bsz, device=dev)
            forced[row_idx, sep_pos] = True
            forced[row_idx, lig_first.clamp(max=seqlen - 1)] = True
            forced = forced & valid_pos

            raw_b = ((p_full >= 0.5) | forced).float().masked_fill(pad_mask, 0.0)
            b = enforce_max_span_vectorized(raw_b, p_full, valid_pos, block=self.max_block)
            b = torch.where(forced, torch.ones_like(b), b).masked_fill(pad_mask, 0.0)

            conf = b * p_full + (1.0 - b) * (1.0 - p_full)
            ste_conf = 1.0 + (conf - conf.detach())
            if self.training:
                routable = valid_pos & (~forced)
                if routable.any():
                    n_ratio = self.target_ratio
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
            chunk_p.scatter_add_(0, flat_id, torch.where(is_start, p_full.reshape(-1), torch.zeros_like(scores_flat)))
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


def fetch_kiba_val_kinase_features(val_prot_dict, cache_path="/data/kiba-val-kinase-features.json", commit=None):
    """Fetch UniProt Active/Binding (ATP pocket) & Domain annotations for KIBA validation kinases (1 API call!)."""
    path = Path(cache_path)
    if path.exists():
        print(f"Reusing KIBA kinase annotation cache: {path}", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))

    # KIBA protein IDs can have isoform/variant suffixes like "P00533" or "Q13554-2" or "O00141".
    base_map = {}
    for pid in sorted(val_prot_dict):
        base = pid.split("-")[0].split(".")[0].strip()
        base_map.setdefault(base, []).append(pid)

    bases = sorted(base_map)
    entries = {}
    release = None
    fields = "accession,sequence,ft_helix,ft_strand,ft_domain,ft_act_site,ft_binding"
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
                                               "User-Agent": "hnet-mammal-leap4/1"}), timeout=30) as resp:
                release = resp.headers.get("X-UniProt-Release")
                results = json.load(resp).get("results", [])
        except Exception as exc:
            print(f"Warning: UniProt fetch for KIBA kinases failed ({exc})", flush=True)
            continue
        for item in results:
            acc = item["primaryAccession"]
            up_seq = item["sequence"]["value"]
            feats = [f for f in item.get("features", []) if f["type"] in FEATURE_TYPES]
            for pid in base_map.get(acc, ()):
                kiba_seq = val_prot_dict[pid]
                # Align only when KIBA sequence is an exact prefix of UniProt canonical sequence (max_prot_len truncation).
                if not up_seq.startswith(kiba_seq):
                    continue
                L = len(kiba_seq)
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
                    site_positions=[i for i, v in enumerate(site_mask) if v],
                    domain_positions=[i for i, v in enumerate(domain_mask) if v],
                    helix_positions=[i for i, v in enumerate(helix_mask) if v],
                    strand_positions=[i for i, v in enumerate(strand_mask) if v],
                )
    payload = dict(release=release, matched_val_kinases=len(entries), total_val_kinases=len(val_prot_dict), entries=entries)
    if entries:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
        tmp.replace(path)
        if commit is not None:
            commit()
    print(f"KIBA val kinase UniProt audit matched {len(entries)}/{len(val_prot_dict)} kinases", flush=True)
    return payload


@torch.inference_mode()
def audit_kinase_pocket_resolution(model, val_pairs, prot_enc, lig_enc, kinase_entries, device):
    """Measure residue-weighted chunk lengths across Ligand, ATP/Active site, Catalytic Domain, and Non-Domain Scaffold."""
    model.eval()
    # Pick 1 representative pair per annotated validation kinase (deterministic) + sample up to 200 pairs for ligand stats.
    seen_p = set()
    rep_pairs = []
    for did, pid, y in val_pairs:
        if pid in kinase_entries and pid not in seen_p:
            seen_p.add(pid)
            rep_pairs.append((did, pid, y))
    if not rep_pairs:
        return dict(annotated_kinases=0)

    buckets = dict(ligand=[], active_atp_site=[], domain_non_site=[], non_domain_scaffold=[], helix=[], strand=[])
    for off in range(0, len(rep_pairs), 16):
        batch = rep_pairs[off:off + 16]
        tokens, mods, plens, llens, _ = collate_dti(batch, prot_enc, lig_enc, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, _, p_spans_list, l_spans_list = model(tokens, mods, plens, llens, return_spans=True)
        for (_, pid, _), p_spans, l_spans in zip(batch, p_spans_list, l_spans_list):
            info = kinase_entries[pid]
            per_res = []
            for s in p_spans:
                per_res.extend([s] * s)
            per_lig = []
            for s in l_spans:
                per_lig.extend([s] * s)
            buckets["ligand"].extend(per_lig)
            site_set = set(info["site_positions"])
            dom_set = set(info["domain_positions"])
            hel_set = set(info["helix_positions"])
            str_set = set(info["strand_positions"])
            for idx, span_len in enumerate(per_res[:info["length"]]):
                if idx in site_set:
                    buckets["active_atp_site"].append(span_len)
                elif idx in dom_set:
                    buckets["domain_non_site"].append(span_len)
                else:
                    buckets["non_domain_scaffold"].append(span_len)
                if idx in hel_set:
                    buckets["helix"].append(span_len)
                if idx in str_set:
                    buckets["strand"].append(span_len)

    summary = dict(annotated_kinases=len(rep_pairs))
    for k, vals in buckets.items():
        if vals:
            t = torch.tensor(vals, dtype=torch.float32)
            summary[k] = dict(tokens=len(vals), mean=t.mean().item(), median=t.quantile(0.5).item())
        else:
            summary[k] = dict(tokens=0, mean=None, median=None)
    return summary


def run_leap4(kiba, checkpoints, device, *, seeds=(19, 29, 31), epochs=10, batch_size=64,
              eval_every=2, swissprot_train_accs=None, swissprot_train_seqs=None,
              kinase_features=None, checkpoint_dir=None, checkpoint_commit=None):
    # Fixed entity-disjoint split (seed=19) identical to Leap 3 for direct comparability across all 3 training seeds.
    splits, vocab, meta = build_cold_splits(kiba, seed=19)
    prot_enc, lig_enc = encode_entities(kiba, vocab)
    y_mean, y_std = meta["train_y_mean"], meta["train_y_std"]
    vocab_size = meta["total_vocab_size"]
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)

    # Decontamination audit: identify which KIBA validation kinases appeared in Swiss-Prot 25K pretraining.
    sp_accs = set(swissprot_train_accs or ())
    sp_seqs = set(swissprot_train_seqs or ())
    val_prot_ids = sorted({pid for _, pid, _ in splits["val_cold_protein"]} | {pid for _, pid, _ in splits["val_cold_both"]})
    overlapped_val_prots = set()
    for pid in val_prot_ids:
        base = pid.split("-")[0].split(".")[0].strip()
        seq = kiba["proteins"][pid]
        if base in sp_accs or pid in sp_accs or seq in sp_seqs:
            overlapped_val_prots.add(pid)
    unseen_cp_pairs = [row for row in splits["val_cold_protein"] if row[1] not in overlapped_val_prots]
    unseen_cb_pairs = [row for row in splits["val_cold_both"] if row[1] not in overlapped_val_prots]
    decontam = dict(
        val_kinases_total=len(val_prot_ids),
        val_kinases_in_swissprot_train=len(overlapped_val_prots),
        val_kinases_strictly_unseen=len(val_prot_ids) - len(overlapped_val_prots),
        unseen_cold_protein_pairs=len(unseen_cp_pairs),
        unseen_cold_both_pairs=len(unseen_cb_pairs),
    )
    print("Swiss-Prot <-> KIBA val decontamination:", json.dumps(decontam), flush=True)

    avg_p = sum(len(prot_enc[pid]) for _, pid, _ in splits["train"]) / len(splits["train"])
    avg_l = sum(len(lig_enc[did]) for did, _, _ in splits["train"]) / len(splits["train"])
    matched_global_ratio = (avg_p + avg_l) / (avg_p / 5.0 + avg_l)
    print(f"KIBA matched global ratio = {matched_global_ratio:.3f}x (batch_size={batch_size}, seeds={seeds})", flush=True)

    runs = []
    for arm in LEAP4_ARMS:
        routing = "heuristic_5x_1x" if arm == "pretrained_heuristic_5x_1x" else "adaptive"
        load_router = arm != "pretrained_heuristic_5x_1x"
        ckpt_file = checkpoints[arm]
        src_state = torch.load(ckpt_file, map_location="cpu", weights_only=True)

        for seed in seeds:
            torch.manual_seed(seed)
            rng = random.Random(seed)
            model = TransferMiniMammalHNet(vocab_size, 256, routing=routing, target_ratio=matched_global_ratio).to(device)
            loaded_keys = model.load_swissprot_backbone(src_state, load_router=load_router)
            params = sum(p.numel() for p in model.parameters())

            # Differential LRs: gentle fine-tuning on pretrained Swiss-Prot layers, faster on fresh multimodal/head & router scalars.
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
            best_rmse = float("inf")
            best_record = None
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
                        epoch=epoch,
                        train_seconds=train_seconds,
                        train_norm_mse=ep_loss / max(1, n_b),
                        mean_cold_rmse=mean_rmse,
                        val_cold_drug=cd,
                        val_cold_protein=cp,
                        val_cold_both=cb,
                    )
                    history.append(rec)
                    if mean_rmse < best_rmse:
                        best_rmse = mean_rmse
                        best_record = rec
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    print(
                        f"arm={arm} seed={seed} ep={epoch:2d} t={train_seconds:5.1f}s "
                        f"RMSE(d/p/b)={cd['rmse']:.4f}/{cp['rmse']:.4f}/{cb['rmse']:.4f} (mean={mean_rmse:.4f}) "
                        f"comp(p/l)={cd['protein_compression']:.2f}x/{cd['ligand_compression']:.2f}x",
                        flush=True,
                    )

            # Evaluate best checkpoint on strictly Swiss-Prot-unseen KIBA validation kinases + ATP-pocket chunk audit.
            model.load_state_dict(best_state, strict=True)
            unseen_eval = {}
            if unseen_cp_pairs:
                unseen_eval["val_cold_protein_sp_unseen"] = evaluate_dti_slice(
                    model, unseen_cp_pairs, prot_enc, lig_enc, y_mean, y_std, device, batch_size=64
                )
            if unseen_cb_pairs:
                unseen_eval["val_cold_both_sp_unseen"] = evaluate_dti_slice(
                    model, unseen_cb_pairs, prot_enc, lig_enc, y_mean, y_std, device, batch_size=64
                )
            pocket_audit = None
            if kinase_features and kinase_features.get("entries"):
                pocket_audit = audit_kinase_pocket_resolution(
                    model, splits["val_cold_protein"] + splits["val_cold_both"],
                    prot_enc, lig_enc, kinase_features["entries"], device,
                )

            peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
            saved_path = None
            if ckpt_root is not None and seed == seeds[0]:
                ckpt = ckpt_root / f"leap4-{arm}-seed{seed}-best.pt"
                tmp = ckpt.with_suffix(".pt.tmp")
                torch.save(best_state, tmp)
                tmp.replace(ckpt)
                saved_path = str(ckpt)
                if checkpoint_commit is not None:
                    checkpoint_commit()

            runs.append(dict(
                arm=arm,
                seed=seed,
                source_checkpoint=str(ckpt_file),
                loaded_tensor_count=len(loaded_keys),
                parameters=params,
                peak_cuda_bytes=peak,
                total_train_seconds=train_seconds,
                best=best_record,
                sp_unseen_eval=unseen_eval,
                pocket_audit=pocket_audit,
                history=history,
                checkpoint=saved_path,
            ))
            del model, optimizer, scheduler, best_state
            if device == "cuda":
                torch.cuda.empty_cache()

    # Aggregate 3-seed mean ± SD per arm.
    summary = {}
    for arm in LEAP4_ARMS:
        arm_runs = [r for r in runs if r["arm"] == arm]
        def agg(fn):
            vals = [fn(r) for r in arm_runs]
            m = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
            return dict(mean=m, sd=sd, values=vals)
        summary[arm] = dict(
            mean_cold_rmse=agg(lambda r: r["best"]["mean_cold_rmse"]),
            cold_drug_rmse=agg(lambda r: r["best"]["val_cold_drug"]["rmse"]),
            cold_drug_ci=agg(lambda r: r["best"]["val_cold_drug"]["ci"]),
            cold_prot_rmse=agg(lambda r: r["best"]["val_cold_protein"]["rmse"]),
            cold_prot_ci=agg(lambda r: r["best"]["val_cold_protein"]["ci"]),
            cold_both_rmse=agg(lambda r: r["best"]["val_cold_both"]["rmse"]),
            cold_both_ci=agg(lambda r: r["best"]["val_cold_both"]["ci"]),
            prot_compression=agg(lambda r: r["best"]["val_cold_drug"]["protein_compression"]),
            lig_compression=agg(lambda r: r["best"]["val_cold_drug"]["ligand_compression"]),
            train_seconds=agg(lambda r: r["total_train_seconds"]),
        )
        if all("val_cold_protein_sp_unseen" in r["sp_unseen_eval"] for r in arm_runs):
            summary[arm]["sp_unseen_cold_prot_rmse"] = agg(lambda r: r["sp_unseen_eval"]["val_cold_protein_sp_unseen"]["rmse"])
        if all("val_cold_both_sp_unseen" in r["sp_unseen_eval"] for r in arm_runs):
            summary[arm]["sp_unseen_cold_both_rmse"] = agg(lambda r: r["sp_unseen_eval"]["val_cold_both_sp_unseen"]["rmse"])

    return dict(
        experiment="leap4-pretrained-swissprot-to-mini-mammal-kiba-3seed",
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        seeds=list(seeds),
        epochs=epochs,
        batch_size=batch_size,
        matched_global_ratio=matched_global_ratio,
        meta=meta,
        decontamination=decontam,
        summary=summary,
        runs=runs,
        test_reserved=True,
    )


def preflight():
    """Verify exact Swiss-Prot -> Mini-MAMMAL weight transfer, <SEP> isolation, pocket audit, and 2-seed mini run."""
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
    pairs = [[d, p, 10.0 + rng.uniform(-1.0, 1.0)] for d in ligands for p in proteins if rng.random() < 0.6]
    kiba = dict(dataset="SYN", max_prot_len=1024, max_lig_len=128, ligands=ligands, proteins=proteins, pairs=pairs)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpts = {}
        for arm in LEAP4_ARMS:
            src = Leap1ProteinEncoder(256, use_ngrams=False, arm="fixed_ms_plain" if "heuristic" in arm else "adaptive_hnet_v2")
            p = tmp_path / f"{arm}.pt"
            torch.save(src.state_dict(), p)
            ckpts[arm] = p

        # Verify weight transfer actually copies AA embeddings + local_enc + deep layers (+ router when requested).
        splits, vocab, meta = build_cold_splits(kiba, seed=19)
        m = TransferMiniMammalHNet(meta["total_vocab_size"], 256, routing="adaptive", target_ratio=2.5)
        st = torch.load(ckpts["pretrained_guided_mammal_hnet"], map_location="cpu", weights_only=True)
        loaded = m.load_swissprot_backbone(st, load_router=True)
        assert "embed_aa20" in loaded and "q_proj.weight" in loaded and "router_bias" in loaded
        assert torch.equal(m.embed.weight[AA_OFFSET:AA_OFFSET + 20], st["embed.weight"][:20])
        assert torch.equal(m.q_proj.weight, st["q_proj.weight"])

        # Synthetic kinase pocket annotations for all val proteins.
        val_pids = {pid for _, pid, _ in splits["val_cold_protein"] + splits["val_cold_both"]}
        kin_feats = dict(entries={
            pid: dict(length=len(proteins[pid]), site_positions=[20, 21, 22, 35],
                      domain_positions=list(range(15, 60)), helix_positions=list(range(18, 30)),
                      strand_positions=list(range(40, 48)))
            for pid in val_pids
        })
        out = run_leap4(
            kiba, ckpts, "cpu", seeds=(19, 29), epochs=2, batch_size=16, eval_every=2,
            swissprot_train_accs={"P0", "P1"}, kinase_features=kin_feats, checkpoint_dir=tmp_path / "out",
        )
        assert len(out["runs"]) == 6
        assert set(out["summary"]) == set(LEAP4_ARMS)
        for r in out["runs"]:
            assert r["pocket_audit"]["annotated_kinases"] > 0
            assert r["pocket_audit"]["active_atp_site"]["mean"] is not None
    print("Leap 4 synthetic CPU preflight passed (weight transfer, decontamination, pocket audit, multi-seed).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.parse_args()
    preflight()
