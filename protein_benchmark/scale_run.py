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

    def forward(self, masked_tokens, lengths, arm, pieces=None):
        lengths = list(lengths)
        embedded = self.embed(masked_tokens)
        residue_positions = torch.arange(masked_tokens.shape[1], device=masked_tokens.device)
        positions = sinusoid(residue_positions, embedded.shape[-1])
        embedded = (embedded + positions).masked_fill(masked_tokens.eq(PAD).unsqueeze(-1), 0)
        local = F.gelu(embedded + self.local(embedded.transpose(1, 2)).transpose(1, 2))

        compact, memberships, sizes = [], [], []
        for row, length in enumerate(lengths):
            features = local[row, :length]
            residue_pos = residue_positions[:length]
            weights = None
            if arm == "adaptive":
                q, k = self.q_proj(features[1:]), self.k_proj(features[:-1])
                probability = 0.5 * (1 - F.cosine_similarity(q, k, dim=-1))
                count = math.ceil(length / 5)
                chosen = probability.argsort(descending=True, stable=True)[:count - 1].sort().values
                starts = F.pad(chosen + 1, (1, 0))
                selected = F.pad(probability[chosen], (1, 0), value=1)
                weights = 1 + (selected - selected.detach())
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
            if arm == "bpe":
                pooled = self.bpe_embed(starts.new_tensor(pieces[row].ids))
            else:
                prefix = F.pad(features.float().cumsum(0), (0, 0, 1, 0))
                pooled = ((prefix[ends] - prefix[starts]) / spans.unsqueeze(-1)).to(features.dtype)
                if weights is not None:
                    pooled = pooled * weights.unsqueeze(-1)
            centers = (starts + ends - 1) / 2
            compact.append(pooled + sinusoid(centers, pooled.shape[-1]))
            memberships.append(torch.searchsorted(starts, residue_pos, right=True) - 1)
            sizes.append(spans)

        compact = pad_sequence(compact, batch_first=True)
        counts = masked_tokens.new_tensor([len(spans) for spans in sizes])
        padding = torch.arange(compact.shape[1], device=compact.device) >= counts.unsqueeze(-1)
        processed = self.deep_norm(self.deep(compact, src_key_padding_mask=padding))
        expanded = pad_sequence([processed[row, indices] for row, indices in enumerate(memberships)],
                                batch_first=True)
        residue_padding = masked_tokens.eq(PAD).unsqueeze(-1)
        decoded_no_skip = self.decoder(expanded + positions, residue_padding)
        decoded_with_skip = self.decoder(self.skip_drop(local) + expanded + positions, residue_padding)
        return self.head(decoded_with_skip), self.head(decoded_no_skip), sizes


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


def run_comparison(groups, device, *, updates=2000, seeds=(19,), batch_size=32,
                   eval_every=500, sanity_gate=False, metadata=None):
    train, validation = groups["train"], groups["validation"]
    calibration = random.Random(107).sample(train, min(len(train), 512))
    tokenizer, train_compression = fit_bpe(train, span_mask_batch(calibration, 107)[0])
    frequencies = Counter(char for _, sequence in train for char in sequence)
    probabilities = torch.tensor([frequencies[char] + 1 for char in ALPHABET], dtype=torch.float64)
    val_targets = span_mask_batch(validation, 173)[1]
    unigram = (-(probabilities / probabilities.sum()).log2())[val_targets[val_targets.ne(-100)]].mean().item()
    print(f"Arm 0 empirical unigram: {unigram:.5f}", flush=True)
    results = []
    for index, seed in enumerate(seeds):
        rng = random.Random(seed)
        schedule = [rng.sample(train, batch_size) for _ in range(updates)]
        for arm in ARMS[index:] + ARMS[:index]:
            torch.manual_seed(seed)
            model = ProteinEncoder(4096).to(device)
            parameters = sum(param.numel() for param in model.parameters())
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
            warmup = min(100, updates)

            def lr_scale(step):
                if step < warmup:
                    return (step + 1) / warmup
                progress = (step - warmup) / max(1, updates - warmup)
                return 0.5 * (1 + math.cos(math.pi * progress))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
            times, readings = [], []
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
                    logits, _, _ = model(tokens, lengths, arm, pieces)
                    loss = masked_bits(logits, targets)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                batch_loss = loss.detach().item()
                if not math.isfinite(batch_loss):
                    raise RuntimeError(f"Nonfinite training loss in {arm}, seed {seed}, update {update}")
                scored = targets.ne(-100).sum().item()
                window_bits += batch_loss * scored
                window_scored += scored
                recent.append((batch_loss * scored, scored))
                if len(recent) > 100:
                    recent.pop(0)
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append(perf_counter() - start)
                if update in (100, 500):
                    recent_bpr = sum(bits for bits, _ in recent) / sum(n for _, n in recent)
                    print(f"seed={seed} arm={arm} update={update} train_bpr_last100={recent_bpr:.5f}",
                          flush=True)
                    if sanity_gate and arm == "uncompressed" and update == 500:
                        if not recent_bpr < unigram - 0.10:
                            raise RuntimeError(f"Sanity gate failed: uncompressed train BPR {recent_bpr:.5f} "
                                               f"must be below {unigram - 0.10:.5f}; aborting before other arms")
                if update % eval_every == 0 or update == updates:
                    metrics = evaluate(model, validation, arm, tokenizer if arm == "bpe" else None,
                                       device, min(batch_size, 12))
                    readings.append(dict(update=update, train_seconds=sum(times[2:]),
                                         train_bpr=window_bits / window_scored, train_scored=window_scored,
                                         train_bpr_last100=sum(bits for bits, _ in recent) / sum(n for _, n in recent),
                                         **metrics))
                    window_bits = window_scored = 0
            peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
            unique_train = len({accession for batch in schedule for accession, _ in batch})
            results.append(dict(seed=seed, arm=arm, unique_train=unique_train, peak_cuda_bytes=peak, readings=readings))
            print(f"seed={seed} arm={arm} updates={updates} train={readings[-1]['train_bpr']:.5f} "
                  f"validation={readings[-1]['with_skip']:.5f}",
                  flush=True)
    return dict(**(metadata or {}), sanity_gate=sanity_gate,
                gate_definition="uncompressed train BPR over updates 401–500 < validation unigram - 0.10",
                optimizer=dict(lr=1e-3, weight_decay=0.01, grad_clip=1.0, warmup_updates=min(100, updates)),
                device=torch.cuda.get_device_name() if device == "cuda" else device,
                train_records=len(train), validation_records=len(validation), updates=updates, batch_size=batch_size,
                warmup_updates_excluded=2, parameters=parameters, bpe_vocab=tokenizer.get_vocab_size(),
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
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        gradients, counts = [], []
        for tokens, lengths, targets, pieces in batches[:2]:
            optimizer.zero_grad(set_to_none=True)
            logits, no_skip, spans = model(tokens, lengths, arm, pieces)
            assert logits.shape == no_skip.shape == (*targets.shape, len(ALPHABET))
            assert torch.isfinite(logits).all() and torch.isfinite(no_skip).all()
            loss = masked_bits(logits, targets)
            assert torch.isfinite(loss)
            loss.backward()
            if arm == "adaptive":
                norms = [layer.weight.grad.norm() for layer in (model.q_proj, model.k_proj)]
                assert all(torch.isfinite(norm) and norm > 0 for norm in norms)
                gradients.append([norm.item() for norm in norms])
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
                           compression=sum(lengths) / sum(counts[-1]), router_grad_norms=gradients)
    assert all_counts["adaptive"] == all_counts["fixed"]
    print(json.dumps(dict(synthetic=True, scored_symbols=val_targets.ne(-100).sum().item(),
                          arm0=unigram_bpr, train_bpe_compression=train_compression, arms=report), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.parse_args()
    preflight()
