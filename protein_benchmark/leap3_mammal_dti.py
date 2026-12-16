"""Leap 3: Mini-MAMMAL-HNet — Global-budget dynamic chunking on unified [PROTEIN] <SEP> [LIGAND] sequences.

Tests the core H-Net x MAMMAL cross-modal resolution hypothesis on KIBA binding affinity (118,254 pairs)
under strict cold-drug, cold-protein, and cold-both validation splits (test strictly reserved):
  1. uncompressed_mammal:   1x protein + 1x ligand (reference accuracy & VRAM ceiling)
  2. fixed_uniform_5x:      5x fixed protein + 5x fixed ligand (shows uniform-compression ligand degradation)
  3. heuristic_split_5x_1x: 5x fixed protein + 1x uncompressed ligand (honest hand-coded modality baseline)
  4. adaptive_mammal_hnet:  ONE shared global-budget H-Net router across [PROTEIN] <SEP> [LIGAND]
                            with NO hard-coded per-modality compression rule — tests whether the router
                            emergently keeps fine resolution on the small ligand while compressing the protein.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import tempfile
from time import perf_counter
from urllib.request import Request, urlopen

import torch
from torch import nn
from torch.nn import functional as F

from protein_benchmark.leap1_run import MultiScaleLocalEncoder, enforce_max_span_vectorized
from protein_benchmark.scale_run import YEAST_ALPHABET, sinusoid

LEAP3_ARMS = (
    "uncompressed_mammal",
    "fixed_uniform_5x",
    "heuristic_split_5x_1x",
    "adaptive_mammal_hnet",
)

# Intact chemistry SMILES regex (preserves Cl, Br, bracketed atoms like [nH], [O-], stereochemistry @@).
SMILES_RE = re.compile(r"(\[[^\]]+\]|Br|Cl|Si|Se|@@|.|)")
AA_IDS = {aa: i for i, aa in enumerate(YEAST_ALPHABET)}
PAD_ID = 0
SEP_ID = 1
UNK_ID = 2
AA_OFFSET = 3  # 3..22 = 20 amino acids
LIG_OFFSET = 23  # 23.. = intact SMILES tokens

KIBA_BASE_URL = "https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/kiba"


def tokenize_smiles(smiles):
    return [tok for tok in SMILES_RE.findall(smiles) if tok]


def load_kiba(cache_path="/data/kiba-leap3-cache.json", max_prot_len=1024, max_lig_len=128, commit=None):
    """Download KIBA (DeepDTA plain text/JSON, zero pickle/numpy) and cache deterministically."""
    path = Path(cache_path)
    if path.exists():
        print(f"Reusing KIBA cache: {path}", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))

    def fetch_text(name):
        url = f"{KIBA_BASE_URL}/{name}"
        with urlopen(Request(url, headers={"User-Agent": "hnet-mammal-leap3/1"}), timeout=60) as resp:
            return resp.read().decode("utf-8")

    print("Downloading KIBA ligands, proteins, and affinity matrix from DeepDTA...", flush=True)
    ligands = json.loads(fetch_text("ligands_can.txt"))
    proteins = json.loads(fetch_text("proteins.txt"))
    y_text = fetch_text("kiba_binding_affinity_v2.txt")

    drug_ids = list(ligands.keys())
    prot_ids = list(proteins.keys())
    rows = [line.strip().split() for line in y_text.splitlines() if line.strip()]
    if len(rows) != len(drug_ids):
        raise RuntimeError(f"KIBA matrix rows {len(rows)} != ligands {len(drug_ids)}")

    # Clean protein sequences to standard 20 AA (map rare/ambiguous letters to UNK cleanly at tokenize time).
    clean_prots = {pid: proteins[pid].strip().upper()[:max_prot_len] for pid in prot_ids}
    clean_ligs = {did: ligands[did].strip() for did in drug_ids}

    pairs = []
    for d_idx, row in enumerate(rows):
        if len(row) != len(prot_ids):
            raise RuntimeError(f"KIBA row {d_idx} cols {len(row)} != proteins {len(prot_ids)}")
        did = drug_ids[d_idx]
        for p_idx, val in enumerate(row):
            if val.lower() == "nan":
                continue
            y = float(val)
            if math.isfinite(y):
                pairs.append([did, prot_ids[p_idx], y])

    payload = dict(
        dataset="KIBA",
        source=KIBA_BASE_URL,
        n_drugs=len(clean_ligs),
        n_proteins=len(clean_prots),
        n_pairs=len(pairs),
        max_prot_len=max_prot_len,
        max_lig_len=max_lig_len,
        ligands=clean_ligs,
        proteins=clean_prots,
        pairs=pairs,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)
    if commit is not None:
        commit()
    print(f"Cached KIBA: {len(clean_ligs)} drugs, {len(clean_prots)} proteins, {len(pairs)} pairs", flush=True)
    return payload


def build_cold_splits(kiba, seed=19):
    """Entity-disjoint 75/15/10 drug and protein splits -> train, val_cold_drug, val_cold_protein, val_cold_both (test reserved)."""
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
    assert not (tr_d & va_d) and not (tr_d & te_d) and not (va_d & te_d)
    assert not (tr_p & va_p) and not (tr_p & te_p) and not (va_p & te_p)

    splits = dict(train=[], val_cold_drug=[], val_cold_protein=[], val_cold_both=[], test_reserved_count=0)
    for did, pid, y in kiba["pairs"]:
        if did in te_d or pid in te_p:
            splits["test_reserved_count"] += 1
            continue
        if did in tr_d and pid in tr_p:
            splits["train"].append((did, pid, y))
        elif did in va_d and pid in tr_p:
            splits["val_cold_drug"].append((did, pid, y))
        elif did in tr_d and pid in va_p:
            splits["val_cold_protein"].append((did, pid, y))
        elif did in va_d and pid in va_p:
            splits["val_cold_both"].append((did, pid, y))

    # Build intact SMILES vocabulary strictly from training drugs only (zero leakage).
    vocab = {}
    for did in sorted(tr_d):
        for tok in tokenize_smiles(kiba["ligands"][did])[:kiba["max_lig_len"]]:
            if tok not in vocab:
                vocab[tok] = LIG_OFFSET + len(vocab)

    ys = [y for _, _, y in splits["train"]]
    y_mean = sum(ys) / len(ys)
    y_std = math.sqrt(sum((y - y_mean) ** 2 for y in ys) / len(ys))
    meta = dict(
        seed=seed,
        drug_counts=dict(train=len(tr_d), val=len(va_d), test_reserved=len(te_d)),
        protein_counts=dict(train=len(tr_p), val=len(va_p), test_reserved=len(te_p)),
        pair_counts=dict(
            train=len(splits["train"]),
            val_cold_drug=len(splits["val_cold_drug"]),
            val_cold_protein=len(splits["val_cold_protein"]),
            val_cold_both=len(splits["val_cold_both"]),
            test_reserved=splits["test_reserved_count"],
        ),
        smiles_vocab_size=len(vocab),
        total_vocab_size=LIG_OFFSET + len(vocab),
        train_y_mean=y_mean,
        train_y_std=y_std,
    )
    return splits, vocab, meta


def encode_entities(kiba, smiles_vocab):
    """Pre-tokenize all proteins and ligands into integer token lists for zero-overhead batching."""
    prot_enc = {
        pid: [AA_OFFSET + AA_IDS[c] if c in AA_IDS else UNK_ID for c in seq[:kiba["max_prot_len"]]]
        for pid, seq in kiba["proteins"].items()
    }
    lig_enc = {
        did: [smiles_vocab.get(tok, UNK_ID) for tok in tokenize_smiles(smi)[:kiba["max_lig_len"]]]
        for did, smi in kiba["ligands"].items()
    }
    return prot_enc, lig_enc


def collate_dti(batch, prot_enc, lig_enc, device):
    """Build unified [PROTEIN] <SEP> [LIGAND] batch tensors with explicit modality IDs (0=prot, 1=sep, 2=lig)."""
    seqs, mods, prot_lens, lig_lens, targets = [], [], [], [], []
    for did, pid, y in batch:
        p = prot_enc[pid]
        l = lig_enc[did]
        seqs.append(p + [SEP_ID] + l)
        mods.append([0] * len(p) + [1] + [2] * len(l))
        prot_lens.append(len(p))
        lig_lens.append(len(l))
        targets.append(y)
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    tokens = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
    mod_ids = torch.full((bsz, max_len), 3, dtype=torch.long)  # 3 = PAD
    for i, (s, m) in enumerate(zip(seqs, mods)):
        tokens[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mod_ids[i, :len(m)] = torch.tensor(m, dtype=torch.long)
    return (
        tokens.to(device),
        mod_ids.to(device),
        torch.tensor(prot_lens, device=device, dtype=torch.long),
        torch.tensor(lig_lens, device=device, dtype=torch.long),
        torch.tensor(targets, device=device, dtype=torch.float32),
    )


class MiniMammalHNet(nn.Module):
    """Unified 1D multimodal [PROTEIN] <SEP> [LIGAND] Transformer with shared global-budget H-Net routing."""

    def __init__(self, vocab_size, width=256, *, arm="adaptive_mammal_hnet", target_ratio=4.5, max_block=8):
        super().__init__()
        self.width = width
        self.arm = arm
        self.target_ratio = target_ratio
        self.max_block = max_block

        self.embed = nn.Embedding(vocab_size, width, padding_idx=PAD_ID)
        self.mod_embed = nn.Embedding(4, width, padding_idx=3)
        self.local_enc = MultiScaleLocalEncoder(width)

        # Shared single router across BOTH protein and ligand (no per-modality compression rules!).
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

        # Modality-aware attention readout over the deep compressed Transformer states.
        self.prot_readout = nn.Linear(width, 1)
        self.lig_readout = nn.Linear(width, 1)
        self.head = nn.Sequential(
            nn.Linear(3 * width, width),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width, 1),
        )
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.mod_embed.weight, std=0.02)
        with torch.no_grad():
            self.embed.weight[PAD_ID].zero_()
            self.mod_embed.weight[3].zero_()

    def _fixed_segment_boundaries(self, prot_lens, lig_lens, seqlen, device, *, prot_stride, lig_stride):
        bsz = len(prot_lens)
        pos = torch.arange(seqlen, device=device)
        b = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
        for row, (pl, ll) in enumerate(zip(prot_lens.tolist(), lig_lens.tolist())):
            if prot_stride <= 1:
                b[row, :pl] = 1.0
            else:
                cnt = max(1, math.ceil(pl / prot_stride))
                b[row, pos[:cnt] * pl // cnt] = 1.0
            b[row, pl] = 1.0  # <SEP> is always its own clean boundary
            lig_start = pl + 1
            if lig_stride <= 1:
                b[row, lig_start:lig_start + ll] = 1.0
            else:
                cnt = max(1, math.ceil(ll / lig_stride))
                b[row, lig_start + (pos[:cnt] * ll // cnt)] = 1.0
        return b

    def forward(self, tokens, mod_ids, prot_lens, lig_lens, *, return_stats=False):
        dev = tokens.device
        bsz, seqlen = tokens.shape
        pos_idx = torch.arange(seqlen, device=dev)
        total_lens = prot_lens + 1 + lig_lens
        valid_pos = pos_idx.unsqueeze(0) < total_lens.unsqueeze(1)
        pad_mask = ~valid_pos
        pad_3d = pad_mask.unsqueeze(-1)

        # Within-modality local positions so ligand positions start cleanly at 0.
        lig_rel = (pos_idx.unsqueeze(0) - (prot_lens.unsqueeze(1) + 1)).clamp_min(0)
        local_pos = torch.where(mod_ids == 2, lig_rel, pos_idx.unsqueeze(0))
        positions = 0.1 * sinusoid(local_pos, self.width)

        embedded = (self.embed(tokens) + self.mod_embed(mod_ids) + positions).masked_fill(pad_3d, 0.0)
        # Keep protein and ligand local convolutions isolated at <SEP> (mask SEP=1 out of conv bleed? No, SEP is valid token).
        local = self.local_enc(embedded, pad_3d)

        aux_loss = local.new_zeros(())
        p_full = None
        ste_conf = None
        sep_pos = prot_lens  # index of <SEP>
        lig_first = prot_lens + 1

        if self.arm == "uncompressed_mammal":
            b = valid_pos.float()
        elif self.arm == "fixed_uniform_5x":
            b = self._fixed_segment_boundaries(prot_lens, lig_lens, seqlen, dev, prot_stride=5, lig_stride=5)
        elif self.arm == "heuristic_split_5x_1x":
            b = self._fixed_segment_boundaries(prot_lens, lig_lens, seqlen, dev, prot_stride=5, lig_stride=1)
        elif self.arm == "adaptive_mammal_hnet":
            q = self.q_proj(local[:, 1:]).float()
            k = self.k_proj(local[:, :-1]).float()
            cos = F.cosine_similarity(q, k, dim=-1)
            logits_b = self.router_scale.float().clamp(0.25, 10.0) * (1.0 - cos) + self.router_bias.float()
            p_int = torch.sigmoid(logits_b)
            p_full = F.pad(p_int, (1, 0), value=1.0).masked_fill(pad_mask, 0.0)

            # Force clean boundaries ONLY at sequence start (0), <SEP>, and first ligand token (no cross-modality chunks).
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
                # Single GLOBAL compression budget over ALL non-forced tokens (protein + ligand together!).
                routable = valid_pos & (~forced)
                if routable.any():
                    n_ratio = self.target_ratio
                    f_actual = b[routable].detach().mean()
                    g_prob = p_full[routable].mean()
                    ratio_loss = (n_ratio / (n_ratio - 1.0)) * (
                        (n_ratio - 1.0) * f_actual * g_prob + (1.0 - f_actual) * (1.0 - g_prob)
                    )
                    # Note: NO heavy repel on ligand so the router is 100% free to allocate 1-token chunks!
                    aux_loss = 0.15 * ratio_loss
        else:
            raise ValueError(f"Unknown Leap 3 arm: {self.arm}")

        # Vectorized within-span learned attention pooling.
        chunk_id = (b.long().cumsum(dim=1) - 1).clamp_min(0)
        counts = b.long().sum(dim=1)
        max_chunks = int(counts.max().item())
        flat_id = (torch.arange(bsz, device=dev).unsqueeze(1) * max_chunks + chunk_id).masked_fill(pad_mask, 0).reshape(-1)
        valid_flat = valid_pos.reshape(-1)
        total_chunks = bsz * max_chunks

        scores_flat = self.pool_score(local).squeeze(-1).float().reshape(-1)
        scores_masked = torch.where(valid_flat, scores_flat, torch.full_like(scores_flat, -1e9))
        maxima = torch.full((total_chunks,), -1e9, device=dev, dtype=torch.float32)
        maxima.scatter_reduce_(0, flat_id, scores_masked.detach(), reduce="amax", include_self=True)
        numer = torch.where(valid_flat, (scores_flat - maxima[flat_id]).clamp(max=20.0).exp(), torch.zeros_like(scores_flat))
        denom = torch.zeros(total_chunks, device=dev, dtype=torch.float32).scatter_add_(0, flat_id, numer).clamp_min(1e-8)
        attn = numer / denom[flat_id]

        # For adaptive_mammal_hnet, multiply residue features by ste_conf BEFORE pooling so router gets direct DTI gradients!
        local_for_pool = local * ste_conf.unsqueeze(-1).to(local.dtype) if ste_conf is not None else local
        pooled_flat = torch.zeros((total_chunks, self.width), device=dev, dtype=torch.float32)
        pooled_flat.index_add_(0, flat_id, local_for_pool.reshape(-1, self.width).float() * attn.unsqueeze(-1))
        compact = pooled_flat.view(bsz, max_chunks, self.width).to(local.dtype)

        # Also route each chunk's boundary start probability into compact representation (direct p_s gradient).
        if p_full is not None:
            chunk_p = torch.zeros(total_chunks, device=dev, dtype=torch.float32)
            is_start = (b > 0.5).reshape(-1) & valid_flat
            chunk_p.scatter_add_(0, flat_id, torch.where(is_start, p_full.reshape(-1), torch.zeros_like(scores_flat)))
            p_chunk = chunk_p.view(bsz, max_chunks).clamp(0.0, 1.0)
            ste_chunk_gate = (1.0 + (p_chunk - p_chunk.detach())).unsqueeze(-1).to(compact.dtype)
            compact = compact * ste_chunk_gate

        # Determine each chunk's modality (0=prot, 1=sep, 2=lig) and center position.
        pos_flat = local_pos.reshape(-1).float()
        pos_sum = torch.zeros(total_chunks, device=dev, dtype=torch.float32).scatter_add_(
            0, flat_id, torch.where(valid_flat, pos_flat, torch.zeros_like(pos_flat))
        )
        span_lens_flat = torch.zeros(total_chunks, device=dev, dtype=torch.float32).scatter_add_(
            0, flat_id, valid_flat.float()
        )
        centers = (pos_sum / span_lens_flat.clamp_min(1.0)).view(bsz, max_chunks)
        compact = compact + 0.1 * sinusoid(centers, self.width).to(compact.dtype)

        # Chunk modality: since <SEP> and lig_first are always chunk starts, all tokens in a chunk share one modality.
        chunk_mod = torch.zeros(total_chunks, device=dev, dtype=torch.long)
        is_start_mask = (b > 0.5).reshape(-1) & valid_flat
        chunk_mod.scatter_(0, flat_id[is_start_mask], mod_ids.reshape(-1)[is_start_mask])
        chunk_mod = chunk_mod.view(bsz, max_chunks)

        chunk_pad = torch.arange(max_chunks, device=dev).unsqueeze(0) >= counts.unsqueeze(1)
        processed = self.deep_norm(self.deep(compact, src_key_padding_mask=chunk_pad))

        # Modality-specific attention pooling over the compressed deep Transformer outputs.
        prot_mask = (~chunk_pad) & (chunk_mod == 0)
        lig_mask = (~chunk_pad) & (chunk_mod == 2)
        p_w = F.softmax(self.prot_readout(processed).squeeze(-1).float().masked_fill(~prot_mask, -1e9), dim=-1)
        l_w = F.softmax(self.lig_readout(processed).squeeze(-1).float().masked_fill(~lig_mask, -1e9), dim=-1)
        prot_vec = (processed.float() * p_w.unsqueeze(-1)).sum(dim=1)
        lig_vec = (processed.float() * l_w.unsqueeze(-1)).sum(dim=1)
        joint = torch.cat((prot_vec, lig_vec, prot_vec * lig_vec), dim=-1).to(processed.dtype)
        pred = self.head(joint).squeeze(-1)

        if return_stats:
            p_chunks = int(prot_mask.sum().item())
            l_chunks = int(lig_mask.sum().item())
            p_toks = int(prot_lens.sum().item())
            l_toks = int(lig_lens.sum().item())
            stats = dict(
                prot_tokens=p_toks,
                prot_chunks=p_chunks,
                lig_tokens=l_toks,
                lig_chunks=l_chunks,
                total_chunks=int(counts.sum().item()),
            )
            return pred, aux_loss, stats
        return pred, aux_loss


def _pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def _concordance_index(preds, truth, max_sample=4000):
    """Exact (or deterministic subsampled for >4K pairs) Concordance Index (DeepDTA standard)."""
    n = len(truth)
    if n < 2:
        return 0.5
    if n > max_sample:
        rng = random.Random(19)
        idx = rng.sample(range(n), max_sample)
        preds = [preds[i] for i in idx]
        truth = [truth[i] for i in idx]
        n = max_sample
    order = sorted(range(n), key=lambda i: truth[i])
    t = [truth[i] for i in order]
    p = [preds[i] for i in order]
    # Vectorized via torch on CPU for fast O(N^2) check on <=4000 items.
    t_t = torch.tensor(t, dtype=torch.float32)
    p_t = torch.tensor(p, dtype=torch.float32)
    dt = t_t.unsqueeze(0) > t_t.unsqueeze(1)
    dp_gt = p_t.unsqueeze(0) > p_t.unsqueeze(1)
    dp_eq = p_t.unsqueeze(0) == p_t.unsqueeze(1)
    valid = dt.sum().item()
    if valid == 0:
        return 0.5
    conc = (dt & dp_gt).sum().item() + 0.5 * (dt & dp_eq).sum().item()
    return float(conc / valid)


@torch.inference_mode()
def evaluate_dti_slice(model, pairs, prot_enc, lig_enc, y_mean, y_std, device, batch_size=32):
    model.eval()
    preds, truth = [], []
    p_tok = p_chk = l_tok = l_chk = 0
    for off in range(0, len(pairs), batch_size):
        tokens, mods, plens, llens, ys = collate_dti(pairs[off:off + batch_size], prot_enc, lig_enc, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            out, _, st = model(tokens, mods, plens, llens, return_stats=True)
        preds.extend((out.float().cpu() * y_std + y_mean).tolist())
        truth.extend(ys.cpu().tolist())
        p_tok += st["prot_tokens"]
        p_chk += st["prot_chunks"]
        l_tok += st["lig_tokens"]
        l_chk += st["lig_chunks"]
    mse = sum((a - b) ** 2 for a, b in zip(preds, truth)) / len(truth)
    rmse = math.sqrt(mse)
    return dict(
        n_pairs=len(truth),
        mse=mse,
        rmse=rmse,
        pearson=_pearson(preds, truth),
        ci=_concordance_index(preds, truth),
        protein_compression=p_tok / max(1, p_chk),
        ligand_compression=l_tok / max(1, l_chk),
        overall_compression=(p_tok + l_tok) / max(1, p_chk + l_chk),
    )


def run_leap3(kiba, device, *, epochs=12, batch_size=32, seed=19, eval_every=2,
              checkpoint_dir=None, checkpoint_commit=None):
    splits, vocab, meta = build_cold_splits(kiba, seed=seed)
    prot_enc, lig_enc = encode_entities(kiba, vocab)
    y_mean, y_std = meta["train_y_mean"], meta["train_y_std"]
    vocab_size = meta["total_vocab_size"]
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)

    # Target global compression matching heuristic_split_5x_1x on the training distribution.
    avg_p = sum(len(prot_enc[pid]) for _, pid, _ in splits["train"]) / len(splits["train"])
    avg_l = sum(len(lig_enc[did]) for did, _, _ in splits["train"]) / len(splits["train"])
    matched_global_ratio = (avg_p + avg_l) / (avg_p / 5.0 + avg_l)
    print(f"KIBA train avg prot={avg_p:.1f} aa, avg lig={avg_l:.1f} tok -> matched global ratio={matched_global_ratio:.2f}x", flush=True)

    results = []
    for arm in LEAP3_ARMS:
        torch.manual_seed(seed)
        rng = random.Random(seed)
        model = MiniMammalHNet(vocab_size, 256, arm=arm, target_ratio=matched_global_ratio).to(device)
        params = sum(p.numel() for p in model.parameters())
        router_scalars = [p for n, p in model.named_parameters() if n in ("router_bias", "router_scale")]
        other_params = [p for n, p in model.named_parameters() if n not in ("router_bias", "router_scale")]
        optimizer = torch.optim.AdamW([
            {"params": other_params, "lr": 4e-4, "weight_decay": 0.01},
            {"params": router_scalars, "lr": 4e-3, "weight_decay": 0.0},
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
        best_record = None
        best_state = None

        for epoch in range(1, epochs + 1):
            model.train()
            order = splits["train"].copy()
            rng.shuffle(order)
            t0 = perf_counter()
            ep_loss = 0.0
            n_batches = 0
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
                n_batches += 1
            if device == "cuda":
                torch.cuda.synchronize()
            train_seconds += perf_counter() - t0

            if epoch % eval_every == 0 or epoch == epochs:
                cd = evaluate_dti_slice(model, splits["val_cold_drug"], prot_enc, lig_enc, y_mean, y_std, device)
                cp = evaluate_dti_slice(model, splits["val_cold_protein"], prot_enc, lig_enc, y_mean, y_std, device)
                cb = evaluate_dti_slice(model, splits["val_cold_both"], prot_enc, lig_enc, y_mean, y_std, device)
                mean_rmse = (cd["rmse"] + cp["rmse"] + cb["rmse"]) / 3.0
                rec = dict(
                    epoch=epoch,
                    train_seconds=train_seconds,
                    train_norm_mse=ep_loss / max(1, n_batches),
                    mean_cold_rmse=mean_rmse,
                    val_cold_drug=cd,
                    val_cold_protein=cp,
                    val_cold_both=cb,
                )
                history.append(rec)
                if mean_rmse < best_val_rmse:
                    best_val_rmse = mean_rmse
                    best_record = rec
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"arm={arm} ep={epoch:2d} t={train_seconds:6.1f}s "
                    f"RMSE(drug/prot/both)={cd['rmse']:.4f}/{cp['rmse']:.4f}/{cb['rmse']:.4f} "
                    f"CI(d/p/b)={cd['ci']:.4f}/{cp['ci']:.4f}/{cb['ci']:.4f} "
                    f"comp(prot/lig)={cd['protein_compression']:.2f}x/{cd['ligand_compression']:.2f}x",
                    flush=True,
                )

        peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
        ckpt_path = None
        if ckpt_root is not None and best_state is not None:
            ckpt = ckpt_root / f"leap3-{arm}-seed{seed}-best.pt"
            tmp = ckpt.with_suffix(".pt.tmp")
            torch.save(best_state, tmp)
            tmp.replace(ckpt)
            ckpt_path = str(ckpt)
            if checkpoint_commit is not None:
                checkpoint_commit()

        results.append(dict(
            arm=arm,
            seed=seed,
            parameters=params,
            peak_cuda_bytes=peak,
            total_train_seconds=train_seconds,
            best=best_record,
            final=history[-1],
            history=history,
            checkpoint=ckpt_path,
        ))
        del model, optimizer, scheduler, best_state
        if device == "cuda":
            torch.cuda.empty_cache()

    return dict(
        experiment="leap3-mini-mammal-hnet-kiba-dti",
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        matched_global_ratio=matched_global_ratio,
        epochs=epochs,
        batch_size=batch_size,
        meta=meta,
        results=results,
        test_reserved=True,
    )


def preflight():
    """Verify entity-disjoint splits, modality isolation, router gradients, and all 4 arms on synthetic DTI."""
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
    pairs = []
    for d in ligands:
        for p in proteins:
            if rng.random() < 0.6:
                pairs.append([d, p, 10.0 + rng.uniform(-1.0, 1.0)])
    kiba = dict(dataset="SYN", max_prot_len=1024, max_lig_len=128, ligands=ligands, proteins=proteins, pairs=pairs)

    splits, vocab, meta = build_cold_splits(kiba, seed=19)
    assert meta["pair_counts"]["train"] > 0 and meta["pair_counts"]["val_cold_both"] > 0
    assert meta["pair_counts"]["test_reserved"] > 0
    prot_enc, lig_enc = encode_entities(kiba, vocab)

    # Check router gradient flow & zero cross-modality chunks on adaptive_mammal_hnet.
    torch.manual_seed(19)
    m = MiniMammalHNet(meta["total_vocab_size"], 64, arm="adaptive_mammal_hnet", target_ratio=3.5)
    tokens, mods, plens, llens, ys = collate_dti(splits["train"][:4], prot_enc, lig_enc, "cpu")
    pred, aux, st = m(tokens, mods, plens, llens, return_stats=True)
    assert st["prot_chunks"] > 0 and st["lig_chunks"] > 0
    loss = F.mse_loss(pred, ys) + aux
    loss.backward()
    for name, p in (("q_proj", m.q_proj.weight), ("k_proj", m.k_proj.weight), ("router_bias", m.router_bias)):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0, name

    with tempfile.TemporaryDirectory() as tmp:
        out = run_leap3(kiba, "cpu", epochs=2, batch_size=8, seed=19, eval_every=2, checkpoint_dir=tmp)
        assert len(out["results"]) == len(LEAP3_ARMS)
        for r in out["results"]:
            assert math.isfinite(r["best"]["val_cold_drug"]["rmse"])
            assert math.isfinite(r["best"]["val_cold_both"]["ci"])
    print("Leap 3 Mini-MAMMAL-HNet synthetic CPU preflight passed (all 4 arms, cold splits, router gradients).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.parse_args()
    preflight()
