"""Matched hierarchical masked-symbol comparison and Swiss-Prot scale run."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
import random
import re
from time import perf_counter
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import torch
from tokenizers import Tokenizer, models, trainers
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


ALPHABET = "0123456789abcdefghij"
IDS = {char: i for i, char in enumerate(ALPHABET)}
MASK, PAD = len(IDS), len(IDS) + 1
ARMS = ("uncompressed", "fixed", "adaptive", "bpe")
YEAST_MANIFEST_SHA256 = "6f2a3f298e4fe435b2757e4c853cd6886cf20e00d93ae799c26acfc75a39d538"
MODEL_ORGANISM_MANIFEST_SHA256 = "9f8005e39a706e0e0e87351f344f48f30b168858b60f0be579b44f499906379b"
YEAST_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


@dataclass
class Pieces:
    ids: list[int]
    offsets: list[tuple[int, int]]


def load_audited_corpus(manifest):
    """Read a pinned housekeeping corpus, reserving the test split."""
    if hashlib.sha256(manifest).hexdigest() not in {YEAST_MANIFEST_SHA256, MODEL_ORGANISM_MANIFEST_SHA256}:
        raise ValueError("Expected a pinned audited housekeeping manifest")
    groups = {"train": [], "validation": []}
    symbols = str.maketrans(YEAST_ALPHABET, ALPHABET)
    for row in csv.DictReader(io.StringIO(manifest.decode("utf-8")), delimiter="\t"):
        if row["split"] in groups and 256 <= len(row["sequence"]) <= 1024:
            groups[row["split"]].append((row["accession"], row["sequence"].translate(symbols)))
    return groups


def load_swissprot(cache_path="/data/swissprot-25k.tsv"):
    """Fetch once, then split by primary Pfam/family; never align all pairs."""
    cache = Path(cache_path)
    fields = ("accession", "sequence", "group")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        url = "https://rest.uniprot.org/uniprotkb/search?" + urlencode({
            "query": "reviewed:true AND length:[256 TO 1024]",
            "fields": "accession,sequence,protein_families,xref_pfam",
            "format": "tsv", "size": 500,
        })
        rows, sequences, accessions = [], set(), set()
        release = None
        while url and len(rows) < 25000:
            with urlopen(Request(url, headers={"Accept": "text/tab-separated-values",
                                                "User-Agent": "hnet-protein-benchmark/1"}), timeout=60) as response:
                current_release = response.headers.get("X-UniProt-Release")
                if release is not None and current_release != release:
                    raise RuntimeError("UniProt release changed during download")
                release = current_release
                link = response.headers.get("Link", "")
                page = response.read().decode("utf-8")
            for row in csv.DictReader(io.StringIO(page), delimiter="\t"):
                accession, sequence = row["Entry"], row["Sequence"]
                if (not 256 <= len(sequence) <= 1024 or set(sequence) - set(YEAST_ALPHABET)
                        or sequence in sequences or accession in accessions):
                    continue
                pfam = re.search(r"PF\d+", row.get("Pfam", ""))
                family = row.get("Protein families", "").split(";")[0].strip()
                group = ("pfam:" + pfam.group() if pfam else
                         "family:" + family if family else "accession:" + accession)
                rows.append(dict(accession=accession, sequence=sequence, group=group))
                sequences.add(sequence)
                accessions.add(accession)
                if len(rows) == 25000:
                    break
            next_page = re.search(r'<([^>]+)>;\s*rel="next"', link)
            url = next_page.group(1) if next_page else None
        if len(rows) != 25000:
            raise RuntimeError(f"Only collected {len(rows)} valid Swiss-Prot records")
        temporary = cache.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(cache)
        print(f"Cached 25,000 Swiss-Prot records, release={release}", flush=True)

    with cache.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == 25000
    assert len({row["accession"] for row in rows}) == len(rows)
    assert len({row["sequence"] for row in rows}) == len(rows)
    by_group = {}
    for row in rows:
        sequence = row["sequence"]
        assert 256 <= len(sequence) <= 1024 and not set(sequence) - set(YEAST_ALPHABET)
        assert row["group"]
        by_group.setdefault(row["group"], []).append(row)

    keys = sorted(by_group)
    random.Random(107).shuffle(keys)
    goals = {"train": 21250, "validation": 2500, "test": 1250}
    splits = {name: [] for name in goals}
    group_ids = {name: set() for name in goals}
    for key in keys:
        name = max(goals, key=lambda split: goals[split] - len(splits[split]))
        splits[name].extend(by_group[key])
        group_ids[name].add(key)
    exact = {name: {row["sequence"] for row in data} for name, data in splits.items()}
    for i, name in enumerate(goals):
        assert splits[name]
        for other in list(goals)[i + 1:]:
            assert not (exact[name] & exact[other])
            assert not (group_ids[name] & group_ids[other])
    counts = {name: len(data) for name, data in splits.items()}
    print(f"Swiss-Prot group-disjoint split: {counts}", flush=True)
    symbols = str.maketrans(YEAST_ALPHABET, ALPHABET)
    groups = {name: [(row["accession"], row["sequence"].translate(symbols))
                     for row in splits[name]] for name in ("train", "validation")}
    return groups, dict(dataset="Swiss-Prot", cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
                        split_seed=107, split_counts=counts,
                        group_counts={name: len(ids) for name, ids in group_ids.items()},
                        cross_split_exact_sequences=0, cross_split_primary_groups=0)


def span_mask_batch(records, seed):
    """Mask separated, uniformly placed 5–10 symbol spans at ~15% coverage."""
    inputs, targets = [], []
    for accession, sequence in records:
        key = hashlib.sha256(f"{seed}:{accession}".encode()).digest()
        rng = random.Random(int.from_bytes(key, "big"))
        length = len(sequence)
        remaining = round(length * 0.15)
        sizes = []
        while remaining > 10:
            span = rng.randint(5, min(10, remaining - 5))
            sizes.append(span)
            remaining -= span
        sizes.append(remaining)

        free = length - sum(sizes) - len(sizes) + 1
        cuts = sorted(rng.sample(range(free + len(sizes)), len(sizes)))
        start = 0
        masked = list(sequence)
        labels = torch.full((length,), -100, dtype=torch.long)
        for index, size in enumerate(sizes):
            gap = cuts[index] if index == 0 else cuts[index] - cuts[index - 1]
            start += gap
            end = start + size
            labels[start:end] = torch.tensor([IDS[char] for char in sequence[start:end]])
            masked[start:end] = "?" * size
            start = end
        inputs.append("".join(masked))
        targets.append(labels)
    return inputs, pad_sequence(targets, batch_first=True, padding_value=-100)


def piece_batch(tokenizer, inputs):
    pieces = []
    for sequence in inputs:
        spans = list(re.finditer(r"\?+|[^?]", sequence))
        visible = "".join(span.group()[0] for span in spans)
        encoding = tokenizer.encode(visible, add_special_tokens=False)
        position = 0
        residue_offsets = []
        for start, end in encoding.offsets:
            if start != position or end <= start:
                raise ValueError("BPE offsets must cover the input once, in order")
            if "?" in visible[start:end] and visible[start:end] != "?":
                raise ValueError("BPE must keep masked spans separate from visible symbols")
            residue_offsets.append((spans[start].start(), spans[end - 1].end()))
            position = end
        if position != len(spans):
            raise ValueError("BPE offsets did not cover the input")
        pieces.append(Pieces(encoding.ids, residue_offsets))
    return pieces


def fit_bpe(train, calibration_inputs):
    best = None
    for vocab_size in (128, 512, 2048, 4096):
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.train_from_iterator(
            (sequence for _, sequence in train),
            trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=list(ALPHABET),
                                special_tokens=["[UNK]", "?"], show_progress=False),
        )
        pieces = piece_batch(tokenizer, calibration_inputs)
        ratio = sum(map(len, calibration_inputs)) / sum(len(item.ids) for item in pieces)
        if best is None or abs(ratio - 5) < best[0]:
            best = abs(ratio - 5), tokenizer, ratio
    return best[1:]


def audited_bpe_check(manifest):
    """Calibrate the tokenizer on training inputs and measure held-out compression."""
    groups = load_audited_corpus(manifest)
    train, validation = groups["train"], groups["validation"]
    train_inputs, _ = span_mask_batch(train, 107)
    val_inputs, targets = span_mask_batch(validation, 173)
    tokenizer, train_ratio = fit_bpe(train, train_inputs)
    pieces = piece_batch(tokenizer, val_inputs)
    val_ratio = sum(map(len, val_inputs)) / sum(len(item.ids) for item in pieces)
    return dict(train_records=len(train), validation_records=len(validation),
                scored_symbols=int(targets.ne(-100).sum()), bpe_vocab_size=tokenizer.get_vocab_size(),
                train_compression=train_ratio, validation_compression=val_ratio,
                compression_gate_passed=4.5 <= val_ratio <= 5.5)


def sinusoid(positions, width):
    scale = torch.exp(-math.log(10_000) * torch.arange(0, width, 2, device=positions.device) / width)
    phase = positions.unsqueeze(-1) * scale
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


class ResidueDecoder(nn.Module):
    """Two shared residual convolutions after expansion; padding stays zero."""

    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv1d(width, width, 5, padding=2) for _ in range(2))

    def forward(self, features, padding):
        features = features.masked_fill(padding, 0)
        for layer in self.layers:
            features = (features + F.gelu(layer(features.transpose(1, 2)).transpose(1, 2)))
            features = features.masked_fill(padding, 0)
        return features


class ProteinEncoder(nn.Module):
    """Shared masked-symbol head over raw, pooled, or BPE representations."""

    def __init__(self, bpe_vocab, width=256):
        super().__init__()
        self.embed = nn.Embedding(PAD + 1, width, padding_idx=PAD)
        self.bpe_embed = nn.Embedding(bpe_vocab, width)
        self.local = nn.Conv1d(width, width, kernel_size=3, padding=1)
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        layer = nn.TransformerEncoderLayer(width, 8, dim_feedforward=1024, batch_first=True, norm_first=True)
        self.deep = nn.TransformerEncoder(layer, 6, enable_nested_tensor=False)
        self.deep_norm = nn.LayerNorm(width)
        self.decoder = ResidueDecoder(width)
        self.skip_drop = nn.Dropout(0.5)
        self.head = nn.Linear(width, len(ALPHABET))
        self.pool_score = nn.Linear(width, 1)
        self.local_norm = nn.LayerNorm(width)
        self.decoder_norm = nn.LayerNorm(width)
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.bpe_embed.weight, std=0.02)
        with torch.no_grad():
            self.embed.weight[PAD].zero_()

    def forward(self, masked_tokens, lengths, arm, pieces=None, *, return_aux=False, router_trace=None):
        lengths = list(lengths)
        embedded = self.embed(masked_tokens)
        residue_positions = torch.arange(masked_tokens.shape[1], device=masked_tokens.device)
        positions = 0.1 * sinusoid(residue_positions, embedded.shape[-1])
        embedded = (embedded + positions).masked_fill(masked_tokens.eq(PAD).unsqueeze(-1), 0)
        local = self.local_norm(F.gelu(embedded + self.local(embedded.transpose(1, 2)).transpose(1, 2)))

        compact, memberships, sizes, confidences, ratio_losses = [], [], [], [], []
        for row, length in enumerate(lengths):
            features = local[row, :length]
            residue_pos = residue_positions[:length]
            ste_conf = None
            if arm == "adaptive":
                q, k = self.q_proj(features[1:]), self.k_proj(features[:-1])
                probability = 0.5 * (1 - F.cosine_similarity(q.float(), k.float(), dim=-1))
                p_full = F.pad(probability, (1, 0), value=1.0)
                count = math.ceil(length / 5)
                chosen = probability.argsort(descending=True, stable=True)[:count - 1].sort().values
                starts = F.pad(chosen + 1, (1, 0))
                b = torch.zeros_like(p_full).scatter_(0, starts, 1.0)
                conf = b * p_full + (1.0 - b) * (1.0 - p_full)
                ste_conf = 1.0 + (conf - conf.detach())
                if self.training:
                    ratio_losses.append(0.05 * (p_full[1:].mean() - 0.2).square())
                if router_trace is not None:
                    router_trace.append((p_full, b, ste_conf))
            elif arm == "fixed":
                count = math.ceil(length / 5)
                starts = residue_pos[:count] * length // count
            elif arm == "bpe":
                starts = residue_pos.new_tensor([begin for begin, _ in pieces[row].offsets])
            elif arm == "uncompressed":
                starts = residue_pos
            else:
                raise ValueError(f"Unknown routing arm: {arm}")

            ends = torch.cat((starts[1:], starts.new_tensor([length])))
            spans = ends - starts
            indices = torch.searchsorted(starts, residue_pos, right=True) - 1
            if arm == "bpe":
                pooled = self.bpe_embed(starts.new_tensor(pieces[row].ids))
            elif arm in ("adaptive", "fixed"):
                # Stable segmented softmax: normalize learned scores inside each span.
                # Scatter reductions avoid a Python/GPU synchronization per chunk.
                scores = self.pool_score(features).squeeze(-1).float()
                maxima = scores.new_full((len(starts),), -torch.inf)
                maxima.scatter_reduce_(0, indices, scores.detach(), reduce="amax", include_self=True)
                numerators = (scores - maxima[indices]).exp()
                denominators = scores.new_zeros(len(starts)).scatter_add_(0, indices, numerators)
                attention = numerators / denominators[indices]
                pooled = features.new_zeros((len(starts), features.shape[-1]), dtype=torch.float32)
                pooled = pooled.index_add(0, indices, features.float() * attention.unsqueeze(-1)).to(features.dtype)
            else:
                pooled = features
            centers = (starts + ends - 1) / 2
            compact.append(pooled + 0.1 * sinusoid(centers, pooled.shape[-1]))
            memberships.append(indices)
            confidences.append(ste_conf)
            sizes.append(spans)

        compact = pad_sequence(compact, batch_first=True)
        counts = masked_tokens.new_tensor([len(spans) for spans in sizes])
        padding = torch.arange(compact.shape[1], device=compact.device) >= counts.unsqueeze(-1)
        processed = self.deep_norm(self.deep(compact, src_key_padding_mask=padding))
        expanded_rows = []
        for row, indices in enumerate(memberships):
            expanded_row = processed[row, indices]
            if confidences[row] is not None:
                expanded_row = expanded_row * confidences[row].unsqueeze(-1)
            expanded_rows.append(expanded_row)
        expanded = pad_sequence(expanded_rows, batch_first=True)
        residue_padding = masked_tokens.eq(PAD).unsqueeze(-1)
        decoded_no_skip = self.decoder(expanded + positions, residue_padding)
        decoded_with_skip = self.decoder(self.skip_drop(local) + expanded + positions, residue_padding)
        outputs = self.head(self.decoder_norm(decoded_with_skip)), self.head(self.decoder_norm(decoded_no_skip)), sizes
        if return_aux:
            aux_loss = torch.stack(ratio_losses).mean() if ratio_losses else local.new_zeros(())
            return (*outputs, aux_loss)
        return outputs


def masked_bits(logits, targets):
    return F.cross_entropy(logits.transpose(1, 2), targets) / math.log(2)


def model_batch(records, seed, tokenizer, device):
    inputs, labels = span_mask_batch(records, seed)
    rows = [torch.tensor([MASK if char == "?" else IDS[char] for char in text]) for text in inputs]
    tokens = pad_sequence(rows, batch_first=True, padding_value=PAD).to(device)
    pieces = piece_batch(tokenizer, inputs) if tokenizer is not None else None
    return tokens, list(map(len, inputs)), labels.to(device), pieces


@torch.inference_mode()
def evaluate(model, records, arm, tokenizer, device, batch_size):
    model.eval()
    grouped = {"256–511": [], "512–1024": []}
    with_bits = without_bits = residues = scored = 0
    for offset in range(0, len(records), batch_size):
        tokens, lengths, targets, pieces = model_batch(records[offset:offset + batch_size], 173, tokenizer, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            with_skip, no_skip, spans = model(tokens, lengths, arm, pieces)
            count = targets.ne(-100).sum().item()
            with_bits += count * masked_bits(with_skip.float(), targets).item()
            without_bits += count * masked_bits(no_skip.float(), targets).item()
        scored += count
        residues += sum(lengths)
        for length, sizes in zip(lengths, spans):
            grouped["256–511" if length < 512 else "512–1024"].extend(sizes.tolist())
    all_spans = [size for sizes in grouped.values() for size in sizes]
    summary = dict(with_skip=with_bits / scored, no_skip=without_bits / scored, scored=scored,
                   residues=residues, chunks=len(all_spans), compression=residues / len(all_spans))
    if arm == "adaptive":
        summary["span_stats"] = {}
        for band, sizes in grouped.items():
            sizes = torch.tensor(sizes, dtype=torch.float32)
            summary["span_stats"][band] = dict(count=len(sizes), std=sizes.std(unbiased=False).item(),
                                                  p90=sizes.quantile(0.90).item())
    if not all(math.isfinite(summary[key]) for key in ("with_skip", "no_skip")):
        raise RuntimeError(f"Nonfinite validation loss in {arm}")
    return summary


def run_audited(manifest, device, *, updates=150, seeds=(19, 29, 31), batch_size=32):
    """Retain the older pinned-manifest entry point."""
    return run_comparison(load_audited_corpus(manifest), device, updates=updates, seeds=seeds,
                          batch_size=batch_size, eval_every=50,
                          metadata=dict(manifest_sha256=hashlib.sha256(manifest).hexdigest()))


def run_comparison(groups, device, *, updates=20000, seeds=(19,), batch_size=32,
                   eval_every=1000, sanity_gate=False, metadata=None, checkpoint_dir=None,
                   checkpoint_every=5000, warmup_updates=200, checkpoint_commit=None):
    train, validation = groups["train"], groups["validation"]
    calibration = random.Random(107).sample(train, min(len(train), 512))
    tokenizer, train_compression = fit_bpe(train, span_mask_batch(calibration, 107)[0])
    checkpoint_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if checkpoint_root is not None:
        checkpoint_root.mkdir(parents=True, exist_ok=True)
    frequencies = Counter(char for _, sequence in train for char in sequence)
    probabilities = torch.tensor([frequencies[char] + 1 for char in ALPHABET], dtype=torch.float64)
    val_targets = span_mask_batch(validation, 173)[1]
    log_bits = -(probabilities / probabilities.sum()).log2()
    unigram = log_bits[val_targets[val_targets.ne(-100)]].mean().item()
    train_log_bits = log_bits.to(device)
    print(f"Arm 0 empirical unigram: {unigram:.5f}", flush=True)
    results = []
    for index, seed in enumerate(seeds):
        rng = random.Random(seed)
        schedule = [rng.sample(train, batch_size) for _ in range(updates)]
        for arm in ARMS[index:] + ARMS[:index]:
            torch.manual_seed(seed)
            model = ProteinEncoder(4096).to(device)
            parameters = sum(param.numel() for param in model.parameters())
            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
            warmup = min(warmup_updates, updates)

            def lr_scale(step):
                if step < warmup:
                    return (step + 1) / warmup
                progress = (step - warmup) / max(1, updates - warmup)
                return 0.5 * (1 + math.cos(math.pi * progress))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
            times, readings, checkpoints = [], [], []
            window_bits = window_scored = 0
            recent = []
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for update, batch in enumerate(schedule, 1):
                model.train()
                start = perf_counter()
                tokens, lengths, targets, pieces = model_batch(
                    batch, seed * 1000 + update, tokenizer if arm == "bpe" else None, device
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    logits, _, _, aux_loss = model(tokens, lengths, arm, pieces, return_aux=True)
                    bpr = masked_bits(logits, targets)
                    loss = bpr + aux_loss
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                batch_loss = bpr.detach().item()
                if not math.isfinite(batch_loss):
                    raise RuntimeError(f"Nonfinite training loss in {arm}, seed {seed}, update {update}")
                scored = targets.ne(-100).sum().item()
                # Identical scored residues for the model and unigram.
                train_unigram_bits = train_log_bits[targets[targets.ne(-100)]].sum().item()
                window_bits += batch_loss * scored
                window_scored += scored
                recent.append((batch_loss * scored, train_unigram_bits, scored))
                if len(recent) > 100:
                    recent.pop(0)
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append(perf_counter() - start)
                if update in (100, 500, 1000) or update % eval_every == 0 or update == updates:
                    recent_scored = sum(n for _, _, n in recent)
                    recent_bpr = sum(bits for bits, _, _ in recent) / recent_scored
                    recent_train_unigram = sum(bits for _, bits, _ in recent) / recent_scored
                    print(f"seed={seed} arm={arm} update={update} train_bpr_last100={recent_bpr:.5f} "
                          f"train_unigram_last100={recent_train_unigram:.5f}", flush=True)
                    if sanity_gate and arm == "uncompressed" and update == 3000:
                        if not recent_bpr < recent_train_unigram - 0.05:
                            raise RuntimeError(f"Sanity gate failed: uncompressed train BPR {recent_bpr:.5f} "
                                               f"must be below {recent_train_unigram - 0.05:.5f}; aborting before other arms")
                if update % eval_every == 0 or update == updates:
                    metrics = evaluate(model, validation, arm, tokenizer if arm == "bpe" else None,
                                       device, min(batch_size, 12))
                    readings.append(dict(update=update, train_seconds=sum(times[2:]),
                                         train_bpr=window_bits / window_scored, train_scored=window_scored,
                                         train_bpr_last100=recent_bpr,
                                         train_unigram_last100=recent_train_unigram,
                                         **metrics))
                    window_bits = window_scored = 0
                if checkpoint_root is not None and update % checkpoint_every == 0:
                    checkpoint = checkpoint_root / f"swissprot-25k-{arm}-seed{seed}-update{update}.pt"
                    temporary = checkpoint.with_suffix(".pt.tmp")
                    torch.save(model.state_dict(), temporary)
                    temporary.replace(checkpoint)
                    checkpoints.append(str(checkpoint))
                    metrics_path = checkpoint.with_suffix(".json")
                    temporary_metrics = metrics_path.with_suffix(".json.tmp")
                    temporary_metrics.write_text(json.dumps(dict(seed=seed, arm=arm, update=update, readings=readings, checkpoints=checkpoints), indent=2, allow_nan=False) + "\n", encoding="utf-8")
                    temporary_metrics.replace(metrics_path)
                    if arm == "bpe":
                        tokenizer.save(str(checkpoint.with_suffix(".tokenizer.json")))
                    if checkpoint_commit is not None:
                        checkpoint_commit()
                    print(f"Saved intermediate checkpoint: {checkpoint}", flush=True)
            peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
            unique_train = len({accession for batch in schedule for accession, _ in batch})
            result = dict(seed=seed, arm=arm, unique_train=unique_train, peak_cuda_bytes=peak, readings=readings)
            if checkpoint_root is not None:
                checkpoint = checkpoint_root / f"swissprot-25k-{arm}-seed{seed}.pt"
                temporary = checkpoint.with_suffix(".pt.tmp")
                torch.save(model.state_dict(), temporary)
                temporary.replace(checkpoint)
                result["checkpoint"] = str(checkpoint)
                result["intermediate_checkpoints"] = checkpoints
                if arm == "bpe":
                    tokenizer_path = checkpoint.with_suffix(".tokenizer.json")
                    tokenizer.save(str(tokenizer_path))
                    result["tokenizer"] = str(tokenizer_path)
            results.append(result)
            print(f"seed={seed} arm={arm} updates={updates} train={readings[-1]['train_bpr']:.5f} "
                  f"validation={readings[-1]['with_skip']:.5f}",
                  flush=True)
    return dict(**(metadata or {}), sanity_gate=sanity_gate,
                gate_definition="uncompressed train BPR over updates 2901–3000 < matched train-mask unigram - 0.05",
                router=dict(ste="full_sequence", pooling="within_span_attention", ratio_target=0.2, ratio_weight=0.05),
                optimizer=dict(lr=5e-4, weight_decay=0.01, grad_clip=1.0, warmup_updates=min(warmup_updates, updates)),
                device=torch.cuda.get_device_name() if device == "cuda" else device,
                train_records=len(train), validation_records=len(validation), updates=updates, batch_size=batch_size,
                checkpoint_every=checkpoint_every, warmup_updates_excluded=2, parameters=parameters, bpe_vocab=tokenizer.get_vocab_size(),
                bpe_train_compression=train_compression, arm0=unigram, results=results)


def preflight():
    torch.set_num_threads(4)
    rng = random.Random(19)
    motifs = ["".join(rng.choices(ALPHABET, k=8)) for _ in range(64)]
    records = [(f"synthetic-{index}", "".join(rng.choices(motifs, k=50))[:rng.randint(256, 400)])
               for index in range(40)]
    train, validation = records[:32], records[32:]
    calibration, _ = span_mask_batch(train, 107)
    tokenizer, train_compression = fit_bpe(train, calibration)
    batches = []
    for step in range(3):
        batch = validation if step == 2 else train[step * 8:(step + 1) * 8]
        inputs, targets = span_mask_batch(batch, 173 + step)
        for text, labels in zip(inputs, targets):
            assert all(5 <= len(span) <= 10 for span in "".join("?" if c == "?" else " " for c in text).split())
            assert labels.ne(-100).sum().item() == round(0.15 * len(text))
        changed = [(accession, "".join(
            ALPHABET[(IDS[char] + 1) % len(ALPHABET)] if masked == "?" else char
            for char, masked in zip(sequence, text))) for (accession, sequence), text in zip(batch, inputs)]
        altered_inputs, altered_targets = span_mask_batch(changed, 173 + step)
        assert altered_inputs == inputs and not torch.equal(altered_targets, targets)
        tokens = pad_sequence([torch.tensor([MASK if char == "?" else IDS[char] for char in text])
                               for text in inputs], batch_first=True, padding_value=PAD)
        batches.append((tokens, list(map(len, inputs)), targets, piece_batch(tokenizer, inputs)))

    frequencies = Counter(char for _, sequence in train for char in sequence)
    probabilities = torch.tensor([frequencies[char] + 1 for char in ALPHABET], dtype=torch.float64)
    log_bits = -(probabilities / probabilities.sum()).log2()
    val_targets = batches[-1][2]
    unigram_bpr = log_bits[val_targets[val_targets.ne(-100)]].mean().item()
    print(f"Synthetic Arm 0 unigram: {unigram_bpr:.5f} bits per masked symbol", flush=True)

    report, all_counts = {}, {}
    for arm in ARMS:
        torch.manual_seed(19)
        model = ProteinEncoder(tokenizer.get_vocab_size())
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        gradients, counts, pool_gradients, ste_checks = [], [], [], []
        for tokens, lengths, targets, pieces in batches[:2]:
            optimizer.zero_grad(set_to_none=True)
            trace = [] if arm == "adaptive" else None
            logits, no_skip, spans, aux = model(tokens, lengths, arm, pieces, return_aux=True, router_trace=trace)
            assert logits.shape == no_skip.shape == (*targets.shape, len(ALPHABET))
            assert torch.isfinite(logits).all() and torch.isfinite(no_skip).all()
            bpr = masked_bits(logits, targets)
            loss = bpr + aux
            assert torch.isfinite(loss)
            if arm == "adaptive":
                # Verify MLM-only gradients separately: the calibration loss must not hide a broken STE.
                params = (model.q_proj.weight, model.k_proj.weight, model.pool_score.weight)
                norms = [grad.norm() for grad in torch.autograd.grad(bpr, params, retain_graph=True)]
                assert all(torch.isfinite(norm) and norm > 0 for norm in norms)
                gradients.append([norm.item() for norm in norms])
                boundary_count = nonboundary_count = 0
                for p_full, b, ste in trace:
                    assert torch.equal(ste, torch.ones_like(ste))
                    derivative, = torch.autograd.grad(ste.sum(), p_full, retain_graph=True)
                    assert torch.equal(derivative, 2 * b - 1)
                    boundary_count += int(b[1:].sum())
                    nonboundary_count += int((1 - b[1:]).sum())
                assert boundary_count > 0 and nonboundary_count > 0
                ste_checks.append(dict(learnable_boundary_positions=boundary_count,
                                       learnable_nonboundary_positions=nonboundary_count))
                assert aux.requires_grad and torch.isfinite(aux)
            else:
                assert aux.item() == 0
            loss.backward()
            if arm in ("adaptive", "fixed"):
                norm = model.pool_score.weight.grad.norm()
                assert torch.isfinite(norm) and norm > 0
                pool_gradients.append(norm.item())
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            counts.append([len(size) for size in spans])
        model.eval()
        with torch.no_grad():
            tokens, lengths, targets, pieces = batches[-1]
            with_skip, no_skip, spans = model(tokens, lengths, arm, pieces)
            counts.append([len(size) for size in spans])
            assert with_skip.shape == no_skip.shape == (*targets.shape, len(ALPHABET))
            assert all(size.sum().item() == length and (size > 0).all() for size, length in zip(spans, lengths))
            losses = [masked_bits(logits, targets).item() for logits in (with_skip, no_skip)]
            assert all(math.isfinite(loss) for loss in losses)
        all_counts[arm] = counts
        report[arm] = dict(with_skip=losses[0], no_skip=losses[1],
                           compression=sum(lengths) / sum(counts[-1]), router_grad_norms=gradients,
                           pool_grad_norms=pool_gradients, ste_checks=ste_checks)
    assert all_counts["adaptive"] == all_counts["fixed"]
    # Fixed-mask overfit diagnostic, not evidence of held-out motif generalization.
    torch.manual_seed(19)
    model = ProteinEncoder(tokenizer.get_vocab_size())
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    tokens, lengths, targets, _ = batches[0]
    matched_unigram = log_bits[targets[targets.ne(-100)]].mean().item()
    model.train()
    start = perf_counter()
    initial_bpr = None
    for step in range(60):
        optimizer.zero_grad(set_to_none=True)
        logits, _, _ = model(tokens, lengths, "uncompressed")
        loss = masked_bits(logits, targets)
        assert torch.isfinite(loss)
        if step == 0:
            initial_bpr = loss.item()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        logits, _, _ = model(tokens, lengths, "uncompressed")
        final_bpr = masked_bits(logits, targets).item()
    threshold = min(unigram_bpr, matched_unigram) - 0.50
    learnability = dict(steps=60, initial_train_bpr=initial_bpr, final_train_bpr=final_bpr,
                        matched_train_unigram=matched_unigram, threshold=threshold,
                        seconds=perf_counter() - start)
    print("Synthetic learnability:", json.dumps(learnability), flush=True)
    assert math.isfinite(final_bpr) and final_bpr < threshold, learnability
    print(json.dumps(dict(synthetic=True, scored_symbols=val_targets.ne(-100).sum().item(),
                          arm0=unigram_bpr, train_bpe_compression=train_compression,
                          learnability=learnability, arms=report), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.parse_args()
    preflight()
