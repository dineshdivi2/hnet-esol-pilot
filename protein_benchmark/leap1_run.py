"""Leap 1: Multi-scale + hashed n-gram local encoder and vectorized global-budget protein routing.

Compares four arms on the pinned 25K Swiss-Prot corpus at matched ~5x compression:
  - fixed_ms_plain:   multi-scale local encoder (no n-grams) + fixed 5x span attention pooling
  - fixed_ms_ngram:   multi-scale + hashed n-gram local encoder + fixed 5x span attention pooling
  - adaptive_hnet_v2: multi-scale + hashed n-gram local encoder + vectorized global-budget H-Net router
                      (H-Net load-balancing ratio loss + anti-clumping + split-vs-merge smooth dechunking)
  - entropy_blt:      multi-scale + hashed n-gram local encoder + BLT-style local-entropy patching
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from protein_benchmark.scale_run import (
    ALPHABET,
    IDS,
    MASK,
    PAD,
    YEAST_ALPHABET,
    ResidueDecoder,
    load_swissprot,
    masked_bits,
    sinusoid,
    span_mask_batch,
)

LEAP1_ARMS = ("fixed_ms_plain", "fixed_ms_ngram", "adaptive_hnet_v2", "entropy_blt")

# Six biologically grounded physicochemical groups over ALPHABET (mapped from YEAST_ALPHABET):
# 0: Hydrophobic (A,I,L,M,F,W,V)  1: Polar (S,T,N,Q)  2: Positive (K,R,H)
# 3: Negative (D,E)               4: Special (C,G,P)  5: Aromatic-polar (Y)
_PHYS_GROUPS = {
    "A": 0, "I": 0, "L": 0, "M": 0, "F": 0, "W": 0, "V": 0,
    "S": 1, "T": 1, "N": 1, "Q": 1,
    "K": 2, "R": 2, "H": 2,
    "D": 3, "E": 3,
    "C": 4, "G": 4, "P": 4,
    "Y": 5,
}
PHYS_TABLE = [_PHYS_GROUPS[aa] for aa in YEAST_ALPHABET] + [6, 6]  # MASK=6, PAD=6


class HashedNgramFeatures(nn.Module):
    """O(1) hashed multi-scale n-gram embeddings (2-mer exact, 3-mer hashed, 4-mer physicochemical).

    Any n-gram touching MASK or PAD maps strictly to bucket 0 (zero vector), preventing target leakage.
    """

    def __init__(self, width, trigram_buckets=2048):
        super().__init__()
        sub = width // 4
        self.trigram_buckets = trigram_buckets
        self.register_buffer("phys_map", torch.tensor(PHYS_TABLE, dtype=torch.long), persistent=False)
        self.embed2 = nn.Embedding(20 * 20 + 1, sub, padding_idx=0)
        self.embed3 = nn.Embedding(trigram_buckets + 1, sub, padding_idx=0)
        self.embed4p = nn.Embedding(6 ** 4 + 1, sub, padding_idx=0)
        self.proj = nn.Linear(3 * sub, width)
        self.gate = nn.Parameter(torch.tensor(0.1))
        for emb in (self.embed2, self.embed3, self.embed4p):
            nn.init.normal_(emb.weight, std=0.02)
            with torch.no_grad():
                emb.weight[0].zero_()

    def forward(self, tokens):
        # tokens: [B, L] with valid amino acids in [0, 19], MASK=20, PAD=21.
        valid = tokens < 20
        t = tokens.clamp(max=19)
        bsz, seqlen = tokens.shape
        dev = tokens.device

        # 2-mer centered at (i-1, i)
        t_m1 = F.pad(t[:, :-1], (1, 0), value=0)
        v_m1 = F.pad(valid[:, :-1], (1, 0), value=False)
        v2 = valid & v_m1
        id2 = torch.where(v2, t_m1 * 20 + t + 1, torch.zeros_like(t))

        # 3-mer centered at (i-1, i, i+1)
        t_p1 = F.pad(t[:, 1:], (0, 1), value=0)
        v_p1 = F.pad(valid[:, 1:], (0, 1), value=False)
        v3 = v_m1 & valid & v_p1
        h3 = ((t_m1 * 401 + t * 37 + t_p1 * 131) % self.trigram_buckets) + 1
        id3 = torch.where(v3, h3, torch.zeros_like(t))

        # 4-mer physicochemical centered at (i-2, i-1, i, i+1)
        phys = self.phys_map[tokens]
        p_m2 = F.pad(phys[:, :-2], (2, 0), value=6)
        p_m1 = F.pad(phys[:, :-1], (1, 0), value=6)
        p_p1 = F.pad(phys[:, 1:], (0, 1), value=6)
        v_m2 = F.pad(valid[:, :-2], (2, 0), value=False)
        v4 = v_m2 & v_m1 & valid & v_p1
        id4 = torch.where(v4, ((p_m2 * 6 + p_m1) * 6 + phys) * 6 + p_p1 + 1, torch.zeros_like(t))

        feats = torch.cat((self.embed2(id2), self.embed3(id3), self.embed4p(id4)), dim=-1)
        out = torch.tanh(self.gate) * self.proj(feats)
        return out.masked_fill(tokens.eq(PAD).unsqueeze(-1), 0.0)


class MultiScaleLocalEncoder(nn.Module):
    """Three residual dilated convolutions (dilations 1, 2, 4 -> RF=15 residues) with padding isolation."""

    def __init__(self, width):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.ModuleDict(dict(
                norm=nn.LayerNorm(width),
                conv=nn.Conv1d(width, width, kernel_size=3, padding=d, dilation=d),
            ))
            for d in (1, 2, 4)
        ])
        self.out_norm = nn.LayerNorm(width)

    def forward(self, x, pad_mask):
        # pad_mask: [B, L, 1] bool
        x = x.masked_fill(pad_mask, 0.0)
        for blk in self.blocks:
            h = blk["norm"](x).masked_fill(pad_mask, 0.0)
            h = F.gelu(blk["conv"](h.transpose(1, 2)).transpose(1, 2))
            x = (x + h).masked_fill(pad_mask, 0.0)
        return self.out_norm(x).masked_fill(pad_mask, 0.0)


class CausalEntropyPatcher(nn.Module):
    """Lightweight causal local predictor (RF=5 left context) for BLT-style entropy patching.

    Trained strictly on visible residue transitions inside the input sequence (zero target leakage).
    """

    def __init__(self, width=64):
        super().__init__()
        self.embed = nn.Embedding(PAD + 1, width, padding_idx=PAD)
        self.conv1 = nn.Conv1d(width, width, kernel_size=5)
        self.conv2 = nn.Conv1d(width, width, kernel_size=3)
        self.head = nn.Linear(width, 20)
        self.register_buffer("threshold", torch.tensor(0.0))
        self.register_buffer("threshold_ready", torch.tensor(False))
        nn.init.normal_(self.embed.weight, std=0.02)
        with torch.no_grad():
            self.embed.weight[PAD].zero_()

    def forward(self, tokens, lengths):
        # Shift right by 1 so logits[:, t] predicts tokens[:, t] from tokens[:, :t] only.
        bsz, seqlen = tokens.shape
        dev = tokens.device
        prev = F.pad(tokens[:, :-1], (1, 0), value=MASK)
        x = self.embed(prev).transpose(1, 2)
        h = F.gelu(self.conv1(F.pad(x, (4, 0))))
        h = F.gelu(self.conv2(F.pad(h, (2, 0))))
        logits = self.head(h.transpose(1, 2))

        # Loss on visible amino-acid positions t >= 1 (never uses masked labels!).
        valid_pos = torch.arange(seqlen, device=dev).unsqueeze(0) < lengths.unsqueeze(1)
        vis_targets = torch.where((tokens < 20) & valid_pos & (torch.arange(seqlen, device=dev).unsqueeze(0) > 0),
                                  tokens, torch.full_like(tokens, -100))
        if vis_targets.ne(-100).any():
            lm_loss = F.cross_entropy(logits.float().transpose(1, 2), vis_targets) / math.log(2)
        else:
            lm_loss = logits.new_zeros(())

        # Per-position predictive entropy H(x_t | x_<t) blended with observed surprise on visible residues.
        with torch.no_grad():
            log_probs = F.log_softmax(logits.float(), dim=-1)
            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(dim=-1)
            safe_tok = tokens.clamp(max=19)
            nll = -log_probs.gather(-1, safe_tok.unsqueeze(-1)).squeeze(-1)
            score = torch.where(tokens < 20, 0.5 * entropy + 0.5 * nll.clamp(max=6.0), entropy)
            score = score.masked_fill(~valid_pos, -1e9)
            interior = valid_pos & (torch.arange(seqlen, device=dev).unsqueeze(0) > 0)
            if interior.any():
                q80 = torch.quantile(score[interior].float(), 0.80)
                if not bool(self.threshold_ready.item()):
                    self.threshold.copy_(q80)
                    if self.training:
                        self.threshold_ready.fill_(True)
                elif self.training:
                    self.threshold.mul_(0.95).add_(0.05 * q80)
        return score, lm_loss


def enforce_max_span_vectorized(b, score, valid_pos, block=8):
    """Guarantee at least one cut per non-overlapping `block`-residue window (zero CPU sync).

    Max span is strictly <= 2 * block - 1 (15 residues for block=8), eliminating megachunks
    while always choosing the router's highest-scoring boundary inside any empty window.
    """
    bsz, seqlen = b.shape
    rem = seqlen % block
    pad_len = (block - rem) % block
    if pad_len:
        b_p = F.pad(b, (0, pad_len), value=0.0)
        s_p = F.pad(score, (0, pad_len), value=-1e9)
        v_p = F.pad(valid_pos, (0, pad_len), value=False)
    else:
        b_p, s_p, v_p = b, score, valid_pos

    n_blk = b_p.shape[1] // block
    b_blk = b_p.view(bsz, n_blk, block)
    s_blk = s_p.view(bsz, n_blk, block).masked_fill(~v_p.view(bsz, n_blk, block), -1e9)
    has_valid = v_p.view(bsz, n_blk, block).any(dim=-1)
    empty = (b_blk.sum(dim=-1) < 0.5) & has_valid
    if empty.any():
        best = s_blk.argmax(dim=-1, keepdim=True)
        add = torch.zeros_like(b_blk).scatter_(-1, best, empty.unsqueeze(-1).to(b_blk.dtype))
        b_blk = (b_blk + add).clamp(max=1.0)
    out = b_blk.view(bsz, -1)[:, :seqlen]
    return out.masked_fill(~valid_pos, 0.0)


class Leap1ProteinEncoder(nn.Module):
    """Vectorized bidirectional protein H-Net supporting fixed, global-budget adaptive, and entropy patching."""

    def __init__(self, width=256, *, use_ngrams=True, arm="adaptive_hnet_v2", target_ratio=5.0, max_block=8):
        super().__init__()
        self.width = width
        self.arm = arm
        self.use_ngrams = use_ngrams
        self.target_ratio = target_ratio
        self.max_block = max_block

        self.embed = nn.Embedding(PAD + 1, width, padding_idx=PAD)
        self.ngram = HashedNgramFeatures(width) if use_ngrams else None
        self.local_enc = MultiScaleLocalEncoder(width)

        # Router parameters (used by adaptive_hnet_v2); identity init aligns step-0 cosine with local dissimilarity.
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        nn.init.eye_(self.q_proj.weight)
        nn.init.eye_(self.k_proj.weight)
        nn.init.zeros_(self.q_proj.bias)
        nn.init.zeros_(self.k_proj.bias)
        self.router_scale = nn.Parameter(torch.tensor(4.0))
        self.router_bias = nn.Parameter(torch.tensor(-0.90))

        # Entropy patcher (used by entropy_blt)
        self.entropy_patcher = CausalEntropyPatcher(64) if arm == "entropy_blt" else None

        self.pool_score = nn.Linear(width, 1)
        layer = nn.TransformerEncoderLayer(width, 8, dim_feedforward=1024, batch_first=True, norm_first=True)
        self.deep = nn.TransformerEncoder(layer, 6, enable_nested_tensor=False)
        self.deep_norm = nn.LayerNorm(width)
        self.decoder = ResidueDecoder(width)
        self.skip_drop = nn.Dropout(0.5)
        self.decoder_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, len(ALPHABET))

        nn.init.normal_(self.embed.weight, std=0.02)
        with torch.no_grad():
            self.embed.weight[PAD].zero_()

    def _fixed_boundaries(self, lengths, seqlen, device):
        bsz = len(lengths)
        pos = torch.arange(seqlen, device=device)
        b = torch.zeros((bsz, seqlen), device=device, dtype=torch.float32)
        for row, length in enumerate(lengths.tolist()):
            count = math.ceil(length / self.target_ratio)
            starts = pos[:count] * length // count
            b[row, starts] = 1.0
        return b

    def forward(self, masked_tokens, lengths, *, return_aux=False, return_router_logits=False):
        dev = masked_tokens.device
        bsz, seqlen = masked_tokens.shape
        lengths_t = torch.as_tensor(lengths, device=dev, dtype=torch.long)
        pos_idx = torch.arange(seqlen, device=dev)
        valid_pos = pos_idx.unsqueeze(0) < lengths_t.unsqueeze(1)
        pad_mask = ~valid_pos
        pad_3d = pad_mask.unsqueeze(-1)

        positions = 0.1 * sinusoid(pos_idx, self.width).unsqueeze(0)
        embedded = self.embed(masked_tokens) + positions
        if self.ngram is not None:
            embedded = embedded + self.ngram(masked_tokens)
        embedded = embedded.masked_fill(pad_3d, 0.0)
        local = self.local_enc(embedded, pad_3d)

        aux_loss = local.new_zeros(())
        p_full = None
        ste_conf = None
        router_logits = None

        if self.arm in ("fixed_ms_plain", "fixed_ms_ngram"):
            b = self._fixed_boundaries(lengths_t, seqlen, dev)
        elif self.arm == "adaptive_hnet_v2":
            q = self.q_proj(local[:, 1:]).float()
            k = self.k_proj(local[:, :-1]).float()
            cos = F.cosine_similarity(q, k, dim=-1)
            logits_b = self.router_scale.float().clamp(0.25, 10.0) * (1.0 - cos) + self.router_bias.float()
            router_logits = F.pad(logits_b, (1, 0), value=0.0)
            p_int = torch.sigmoid(logits_b)
            p_full = F.pad(p_int, (1, 0), value=1.0).masked_fill(pad_mask, 0.0)
            raw_b = (p_full >= 0.5).float()
            raw_b[:, 0] = 1.0
            raw_b = raw_b.masked_fill(pad_mask, 0.0)
            b = enforce_max_span_vectorized(raw_b, p_full, valid_pos, block=self.max_block)
            b[:, 0] = 1.0

            # Confidence STE for non-boundary positions + H-Net global ratio loss + anti-clumping.
            conf = b * p_full + (1.0 - b) * (1.0 - p_full)
            ste_conf = 1.0 + (conf - conf.detach())
            if self.training:
                interior = valid_pos & (pos_idx.unsqueeze(0) > 0)
                if interior.any():
                    n_ratio = self.target_ratio
                    f_actual = b[interior].detach().mean()
                    g_prob = p_full[interior].mean()
                    ratio_loss = (n_ratio / (n_ratio - 1.0)) * (
                        (n_ratio - 1.0) * f_actual * g_prob + (1.0 - f_actual) * (1.0 - g_prob)
                    )
                    # Penalize consecutive 1-residue cuts unless strongly demanded by MLM loss.
                    adj_valid = interior[:, 1:] & interior[:, :-1]
                    repel = (p_full[:, 1:] * p_full[:, :-1])[adj_valid].mean() if adj_valid.any() else local.new_zeros(())
                    aux_loss = 0.12 * ratio_loss + 0.02 * repel
        elif self.arm == "entropy_blt":
            score, lm_loss = self.entropy_patcher(masked_tokens, lengths_t)
            raw_b = (score >= self.entropy_patcher.threshold).float()
            raw_b[:, 0] = 1.0
            raw_b = raw_b.masked_fill(pad_mask, 0.0)
            b = enforce_max_span_vectorized(raw_b, score, valid_pos, block=self.max_block)
            b[:, 0] = 1.0
            if self.training:
                aux_loss = 0.1 * lm_loss
        else:
            raise ValueError(f"Unknown Leap 1 arm: {self.arm}")

        # Vectorized within-span learned attention pooling across the whole batch (1 scalar sync for max_chunks).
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

        pooled_flat = torch.zeros((total_chunks, self.width), device=dev, dtype=torch.float32)
        pooled_flat.index_add_(0, flat_id, local.reshape(-1, self.width).float() * attn.unsqueeze(-1))
        compact = pooled_flat.view(bsz, max_chunks, self.width).to(local.dtype)

        # Compute chunk center positions for sinusoidal positional encoding.
        pos_flat = pos_idx.unsqueeze(0).expand(bsz, -1).reshape(-1).float()
        pos_sum = torch.zeros(total_chunks, device=dev, dtype=torch.float32).scatter_add_(
            0, flat_id, torch.where(valid_flat, pos_flat, torch.zeros_like(pos_flat))
        )
        span_lens_flat = torch.zeros(total_chunks, device=dev, dtype=torch.float32).scatter_add_(
            0, flat_id, valid_flat.float()
        )
        centers = (pos_sum / span_lens_flat.clamp_min(1.0)).view(bsz, max_chunks)
        compact = compact + 0.1 * sinusoid(centers, self.width).to(compact.dtype)

        chunk_pad = torch.arange(max_chunks, device=dev).unsqueeze(0) >= counts.unsqueeze(1)
        processed = self.deep_norm(self.deep(compact, src_key_padding_mask=chunk_pad))

        # Expand back to residue positions.
        gather_idx = chunk_id.unsqueeze(-1).expand(-1, -1, self.width)
        z_curr = processed.gather(1, gather_idx)
        if p_full is not None:
            # Bidirectional split-vs-merge smooth dechunking: direct gradient into boundary probability p_s.
            chunk_p = torch.zeros(total_chunks, device=dev, dtype=torch.float32)
            is_start = (b > 0.5).reshape(-1) & valid_flat
            chunk_p.scatter_add_(0, flat_id, torch.where(is_start, p_full.reshape(-1), torch.zeros_like(scores_flat)))
            p_chunk = chunk_p.view(bsz, max_chunks).gather(1, chunk_id).clamp(0.0, 1.0)
            prev_id = (chunk_id - 1).clamp_min(0).unsqueeze(-1).expand(-1, -1, self.width)
            z_prev = processed.gather(1, prev_id)
            p_w = p_chunk.unsqueeze(-1).to(z_curr.dtype)
            expanded = (p_w * z_curr + (1.0 - p_w) * z_prev) * ste_conf.unsqueeze(-1).to(z_curr.dtype)
        else:
            expanded = z_curr
        expanded = expanded.masked_fill(pad_3d, 0.0)

        decoded_no_skip = self.decoder(expanded + positions, pad_3d)
        decoded_with_skip = self.decoder(self.skip_drop(local) + expanded + positions, pad_3d)
        logits_with_skip = self.head(self.decoder_norm(decoded_with_skip))
        logits_no_skip = self.head(self.decoder_norm(decoded_no_skip))

        span_lens = span_lens_flat.long().view(bsz, max_chunks)
        sizes = [span_lens[row, :counts[row]].detach() for row in range(bsz)]
        if return_router_logits:
            if return_aux:
                return logits_with_skip, logits_no_skip, sizes, aux_loss, router_logits
            return logits_with_skip, logits_no_skip, sizes, router_logits
        if return_aux:
            return logits_with_skip, logits_no_skip, sizes, aux_loss
        return logits_with_skip, logits_no_skip, sizes


def make_batch(records, seed, device):
    inputs, labels = span_mask_batch(records, seed)
    rows = [torch.tensor([MASK if ch == "?" else IDS[ch] for ch in text], dtype=torch.long) for text in inputs]
    tokens = pad_sequence(rows, batch_first=True, padding_value=PAD).to(device)
    return tokens, list(map(len, inputs)), labels.to(device)


@torch.inference_mode()
def evaluate_leap1(model, records, device, batch_size=16):
    model.eval()
    grouped = {"256–511": [], "512–1024": []}
    with_bits = without_bits = residues = scored = 0
    for offset in range(0, len(records), batch_size):
        tokens, lengths, targets = make_batch(records[offset:offset + batch_size], 173, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            with_skip, no_skip, spans = model(tokens, lengths)
            count = targets.ne(-100).sum().item()
            with_bits += count * masked_bits(with_skip.float(), targets).item()
            without_bits += count * masked_bits(no_skip.float(), targets).item()
        scored += count
        residues += sum(lengths)
        for length, sizes in zip(lengths, spans):
            grouped["256–511" if length < 512 else "512–1024"].extend(sizes.cpu().tolist())
    all_spans = [s for vals in grouped.values() for s in vals]
    all_t = torch.tensor(all_spans, dtype=torch.float32)
    summary = dict(
        with_skip=with_bits / scored,
        no_skip=without_bits / scored,
        scored=scored,
        residues=residues,
        chunks=len(all_spans),
        compression=residues / len(all_spans),
        span_mean=all_t.mean().item(),
        span_std=all_t.std(unbiased=False).item(),
        span_p90=all_t.quantile(0.90).item(),
        span_max=int(all_t.max().item()),
    )
    if not all(math.isfinite(summary[k]) for k in ("with_skip", "no_skip")):
        raise RuntimeError(f"Nonfinite validation loss in {model.arm}")
    return summary


@torch.no_grad()
def extract_leap1_probe(model, records, device, batch_size=16):
    model.eval()
    model.requires_grad_(False)
    features_ns, features_ws, sizes = {}, {}, {}
    captures = []
    hook = model.decoder.register_forward_hook(lambda module, args, output: captures.append(output))
    try:
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            seqs = [r["sequence"] for r in batch]
            lengths = list(map(len, seqs))
            tokens = pad_sequence(
                [torch.tensor([IDS[c] for c in s], dtype=torch.long) for s in seqs],
                batch_first=True, padding_value=PAD,
            ).to(device)
            captures.clear()
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                _, _, spans = model(tokens, lengths)
            assert len(captures) == 2
            for j, r in enumerate(batch):
                a, length = r["accession"], lengths[j]
                sizes[a] = spans[j].cpu().tolist()
                assert sum(sizes[a]) == length and min(sizes[a]) > 0
                if r["has_ss"]:
                    features_ns[a] = captures[0][j, :length].detach().to("cpu", torch.float16)
                    features_ws[a] = captures[1][j, :length].detach().to("cpu", torch.float16)
    finally:
        hook.remove()
    return features_ns, features_ws, sizes


def run_leap1(groups, device, *, updates=10000, seed=19, batch_size=32, eval_every=1000,
              warmup_updates=500, metadata=None, checkpoint_dir=None, checkpoint_commit=None,
              labeled_val=None):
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

    rng = random.Random(seed)
    schedule = [rng.sample(train, batch_size) for _ in range(updates)]
    results = []
    probe_a, probe_b_ns, probe_b_ws = {}, {}, {}

    # Prepare frozen probe split if labeled validation records are supplied.
    probe_eligible = probe_train_ids = probe_eval_ids = None
    if labeled_val is not None:
        from protein_benchmark.probe_20k import audit, linear_probe, probe_split, random_chunks
        probe_train_ids, probe_eval_ids, reason = probe_split(labeled_val)
        if reason is not None:
            raise RuntimeError(f"Unexpected infeasible probe split: {reason}")
        probe_eligible = [r for r in labeled_val if r["has_ss"] or r["has_domain"]]
        ss_records = [r for r in probe_eligible if r["has_ss"]]

    for arm in LEAP1_ARMS:
        torch.manual_seed(seed)
        use_ngrams = arm != "fixed_ms_plain"
        model = Leap1ProteinEncoder(256, use_ngrams=use_ngrams, arm=arm).to(device)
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
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        for update, batch in enumerate(schedule, 1):
            model.train()
            start = perf_counter()
            tokens, lengths, targets = make_batch(batch, seed * 1000 + update, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits, _, _, aux_loss = model(tokens, lengths, return_aux=True)
                bpr = masked_bits(logits, targets)
                loss = bpr + aux_loss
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
                    **metrics,
                ))
                window_bits = window_scored = 0
                print(
                    f"arm={arm} u={update} t={readings[-1]['train_seconds']:.1f}s "
                    f"val={metrics['with_skip']:.5f} noskip={metrics['no_skip']:.5f} "
                    f"comp={metrics['compression']:.3f}x span_std={metrics['span_std']:.2f} "
                    f"span_max={metrics['span_max']}",
                    flush=True,
                )

        peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
        ckpt_path = None
        if checkpoint_root is not None:
            ckpt = checkpoint_root / f"leap1-{arm}-seed{seed}-update{updates}.pt"
            tmp = ckpt.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(ckpt)
            ckpt_path = str(ckpt)
            if checkpoint_commit is not None:
                checkpoint_commit()

        results.append(dict(
            arm=arm,
            seed=seed,
            parameters=params,
            use_ngrams=use_ngrams,
            peak_cuda_bytes=peak,
            readings=readings,
            checkpoint=ckpt_path,
        ))

        if labeled_val is not None:
            features_ns, features_ws, sizes = extract_leap1_probe(model, probe_eligible, device)
            probe_a[arm] = audit(probe_eligible, {a: [s] for a, s in sizes.items()})
            if arm == "adaptive_hnet_v2":
                probe_a["random_matched_adaptive"] = audit(probe_eligible, random_chunks(probe_eligible, sizes), repeats=10)
            probe_b_ns[arm] = linear_probe(ss_records, features_ns, probe_train_ids, probe_eval_ids, device, epochs=15)
            probe_b_ws[arm] = linear_probe(ss_records, features_ws, probe_train_ids, probe_eval_ids, device, epochs=15)
            print(
                f"Probe {arm}: SS_F1={probe_a[arm]['boundaries']['secondary_structure']['f1']:.4f} "
                f"Dom_F1={probe_a[arm]['boundaries']['domain']['f1']:.4f} | "
                f"SS3 no_skip F1={probe_b_ns[arm]['macro_f1']:.4f} "
                f"with_skip F1={probe_b_ws[arm]['macro_f1']:.4f}",
                flush=True,
            )
            del features_ns, features_ws

        del model, optimizer, scheduler
        if device == "cuda":
            torch.cuda.empty_cache()

    return dict(
        **(metadata or {}),
        experiment="leap1-multiscale-ngram-global-hnet",
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        train_records=len(train),
        validation_records=len(validation),
        updates=updates,
        batch_size=batch_size,
        seed=seed,
        arm0_val_unigram=arm0,
        results=results,
        probe_a=probe_a,
        probe_b_no_skip=probe_b_ns,
        probe_b_with_skip=probe_b_ws,
        test_reserved=True,
    )


def preflight():
    """Verify zero target leakage, padding isolation, router/n-gram gradients, and inline probes on CPU."""
    torch.set_num_threads(2)
    rng = random.Random(19)
    records = [(f"syn-{i}", "".join(rng.choices(ALPHABET, k=64 + i * 7))) for i in range(12)]
    train, val = records[:8], records[8:]

    # 1. Target isolation & padding invariance for every arm.
    for arm in LEAP1_ARMS:
        torch.manual_seed(19)
        model = Leap1ProteinEncoder(64, use_ngrams=(arm != "fixed_ms_plain"), arm=arm)
        model.eval()
        tokens, lengths, targets = make_batch(val, 173, "cpu")
        with torch.no_grad():
            w1, n1, s1 = model(tokens, lengths)
            # Altering hidden targets cannot affect model input or outputs.
            alt_val = []
            for idx, (acc, seq) in enumerate(val):
                masked = span_mask_batch([(acc, seq)], 173)[0][0]
                mut = "".join(ALPHABET[(IDS[c] + 1) % 20] if m == "?" else c for c, m in zip(seq, masked))
                alt_val.append((acc, mut))
            tokens2, lengths2, _ = make_batch(alt_val, 173, "cpu")
            assert torch.equal(tokens, tokens2)
            w2, n2, s2 = model(tokens2, lengths2)
            assert torch.equal(w1, w2) and torch.equal(n1, n2)
            for a_s, b_s in zip(s1, s2):
                assert torch.equal(a_s, b_s)
                assert int(a_s.max().item()) <= 15

            # Extra right-padding must not change unpadded positions.
            tokens_pad = F.pad(tokens, (0, 11), value=PAD)
            wp, np_, _ = model(tokens_pad, lengths)
            for row, length in enumerate(lengths):
                assert torch.allclose(w1[row, :length], wp[row, :length], atol=1e-5)
                assert torch.allclose(n1[row, :length], np_[row, :length], atol=1e-5)

    # 2. Gradient flow check on adaptive_hnet_v2 (router, n-gram, pool_score) & entropy_blt.
    for arm in ("adaptive_hnet_v2", "entropy_blt"):
        torch.manual_seed(19)
        model = Leap1ProteinEncoder(64, use_ngrams=True, arm=arm)
        model.train()
        tokens, lengths, targets = make_batch(train[:4], 99, "cpu")
        logits, _, spans, aux = model(tokens, lengths, return_aux=True)
        loss = masked_bits(logits, targets) + aux
        loss.backward()
        assert model.ngram.gate.grad is not None and model.ngram.gate.grad.abs().item() > 0
        assert model.pool_score.weight.grad is not None and model.pool_score.weight.grad.abs().sum().item() > 0
        if arm == "adaptive_hnet_v2":
            for name, param in (("q_proj", model.q_proj.weight), ("k_proj", model.k_proj.weight),
                                ("router_bias", model.router_bias)):
                assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum().item() > 0, name
        else:
            assert model.entropy_patcher.head.weight.grad is not None
            assert model.entropy_patcher.head.weight.grad.abs().sum().item() > 0

    # 3. End-to-end mini run with inline probes.
    from protein_benchmark.probe_20k import annotated_records
    def feat(kind, a, b):
        return dict(type=kind, location=dict(start=dict(value=a), end=dict(value=b)))
    val_dicts, entries = [], {}
    for i, (acc, seq) in enumerate(val):
        val_dicts.append(dict(accession=acc, sequence=seq, group=f"pfam:{i}", original=seq))
        entries[acc] = dict(features=[feat("Helix", 5, 16), feat("Beta strand", 22, 30),
                                      feat("Domain", 4, 48), feat("Active site", 25, 25)])
    labeled = annotated_records(val_dicts, entries)
    with tempfile.TemporaryDirectory() as tmp:
        out = run_leap1(dict(train=train, validation=val), "cpu", updates=3, seed=19, batch_size=4,
                        eval_every=3, warmup_updates=1, checkpoint_dir=tmp, labeled_val=labeled)
        assert len(out["results"]) == len(LEAP1_ARMS)
        assert set(out["probe_b_no_skip"]) == set(LEAP1_ARMS)
        assert set(out["probe_b_with_skip"]) == set(LEAP1_ARMS)
        assert "random_matched_adaptive" in out["probe_a"]
    print("Leap 1 synthetic CPU preflight passed (all 4 arms, leakage/padding/gradients/inline probes).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.parse_args()
    preflight()
