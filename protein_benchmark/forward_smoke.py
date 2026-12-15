"""Run forward-only routing checks on CPU with paired masked residue inputs."""

import argparse
import json
import math

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .protocol import RESIDUES, Record, compression_by_length, fixed_starts, masked_example


TOKENS = {residue: index for index, residue in enumerate(sorted(RESIDUES))}
MASK = len(TOKENS)
PAD = MASK + 1


def encode(inputs):
    return pad_sequence([torch.tensor([MASK if char == "?" else TOKENS[char] for char in sequence])
                         for sequence in inputs], batch_first=True, padding_value=PAD)


class ForwardModel(nn.Module):
    """Small shared bidirectional forward path for checking shapes and routing budgets."""

    def __init__(self, width=16):
        super().__init__()
        self.embed = nn.Embedding(PAD + 1, width, padding_idx=PAD)
        self.local = nn.Conv1d(width, width, 3, padding=1)
        self.router = nn.Linear(width, 1)
        block = nn.TransformerEncoderLayer(width, 2, 2 * width, dropout=0, batch_first=True)
        self.deep = nn.TransformerEncoder(block, 1, enable_nested_tensor=False)
        self.head = nn.Linear(width, len(TOKENS))

    def forward(self, tokens, routing, *, sample_routes=False):
        if routing not in {"adaptive", "fixed", "uncompressed"}:
            raise ValueError(f"Unknown routing mode: {routing}")
        residue_counts = tokens.ne(PAD).sum(dim=1).tolist()
        embedded = self.embed(tokens)
        local = embedded + self.local(embedded.transpose(1, 2)).transpose(1, 2)
        pooled, membership, boundaries, log_probabilities = [], [], [], []
        for features, size in zip(local, residue_counts):
            features = features[:size]
            count = math.ceil(size / 5)
            if routing == "adaptive":
                scores = self.router(features[1:]).squeeze(-1)
                if sample_routes and count > 1:
                    order = torch.multinomial(scores.detach().softmax(0), count - 1, replacement=False)
                    remaining = torch.ones_like(scores, dtype=torch.bool)
                    remaining[order] = False
                    ordered = torch.cat((scores[order], scores[remaining]))
                    denominators = ordered.flip(0).logcumsumexp(0).flip(0)[:len(order)]
                    log_probabilities.append((scores[order] - denominators).sum())
                else:
                    order = scores.argsort(descending=True, stable=True)[:count - 1]
                    log_probabilities.append(scores.sum() * 0)
                selected = order.sort().values + 1
                starts = torch.cat((selected.new_zeros(1), selected))
            elif routing == "fixed":
                starts = torch.tensor(fixed_starts(size, count), device=tokens.device)
            else:
                starts = torch.arange(size, device=tokens.device)
            group = torch.searchsorted(starts, torch.arange(size, device=tokens.device), right=True) - 1
            means = features.new_zeros((len(starts), features.shape[-1])).index_add(0, group, features)
            means = means / group.bincount(minlength=len(starts)).unsqueeze(-1)
            boundaries.append(starts)
            membership.append(group)
            pooled.append(means)

        compact = pad_sequence(pooled, batch_first=True)
        deep_padding = torch.arange(compact.shape[1], device=tokens.device) >= torch.tensor(
            [len(starts) for starts in boundaries], device=tokens.device
        ).unsqueeze(1)
        processed = self.deep(compact, src_key_padding_mask=deep_padding)
        expanded = pad_sequence([features[group] for features, group in zip(processed, membership)],
                                batch_first=True)
        policy_log_probs = torch.stack(log_probabilities) if log_probabilities else None
        return self.head(local + expanded), boundaries, policy_log_probs


@torch.inference_mode()
def check_forward(records):
    torch.manual_seed(19)
    model = ForwardModel().eval()
    paired = [masked_example(record, 19) for record in records]
    tokens = encode([inputs for inputs, _, _ in paired])

    changed = []
    for record, (_, positions, _) in zip(records, paired):
        residues = list(record.sequence)
        for position in positions:
            residues[position] = "A" if residues[position] != "A" else "V"
        changed_record = Record(record.accession, record.family, record.split, "".join(residues))
        changed.append(masked_example(changed_record, 19))
    changed_tokens = encode([inputs for inputs, _, _ in changed])
    torch.testing.assert_close(tokens, changed_tokens, rtol=0, atol=0)

    lengths = [len(record.sequence) for record in records]
    counts = {}
    starts_by_routing = {}
    for routing in ("adaptive", "fixed", "uncompressed"):
        logits, boundaries, _ = model(tokens, routing)
        changed_logits, changed_boundaries, _ = model(changed_tokens, routing)
        torch.testing.assert_close(logits, changed_logits, rtol=0, atol=0)
        torch.testing.assert_close(boundaries, changed_boundaries, rtol=0, atol=0)
        assert logits.shape == (*tokens.shape, len(TOKENS)) and torch.isfinite(logits).all()
        for index, (size, starts, (_, positions, labels)) in enumerate(zip(lengths, boundaries, paired)):
            assert starts[0] == 0 and starts[-1] < size and (starts.diff() > 0).all()
            single_logits, single_starts, _ = model(tokens[index:index + 1, :size], routing)
            torch.testing.assert_close(logits[index, :size], single_logits[0], rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(starts, single_starts[0], rtol=0, atol=0)
            targets = torch.tensor([TOKENS[residue] for residue in labels])
            assert nn.functional.cross_entropy(logits[index, list(positions)], targets).isfinite()
        counts[routing] = [len(starts) for starts in boundaries]
        starts_by_routing[routing] = [starts.tolist() for starts in boundaries]
    assert counts["adaptive"] == counts["fixed"] == [math.ceil(length / 5) for length in lengths]
    assert counts["uncompressed"] == lengths
    assert starts_by_routing["adaptive"] != starts_by_routing["fixed"]
    return {
        "lengths": lengths,
        "masked_positions": sum(len(positions) for _, positions, _ in paired),
        "chunk_counts": counts,
        "compression": compression_by_length(zip(lengths, counts["adaptive"], counts["fixed"])),
    }


def synthetic_records():
    generator = torch.Generator().manual_seed(11)
    alphabet = sorted(RESIDUES)
    records = []
    for length in (157, 357, 641):
        sample = torch.randint(len(alphabet), (length,), generator=generator).tolist()
        records.append(Record(str(length), "synthetic", "test", "".join(alphabet[index] for index in sample)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yeast", action="store_true", help="Use the reviewed yeast fixture from UniProt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.yeast:
        from .yeast_smoke import fetch_fixture

        release, records = fetch_fixture()
        source = f"UniProt {release}"
    else:
        records = synthetic_records()
        source = "synthetic"
    print(json.dumps(dict(check_forward(records), source=source), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
