"""Verify optimizer updates for the three routing arms on the bounded CPU/GPU fixture."""

import argparse
import json
import math

import torch
from torch.nn.functional import cross_entropy

from .forward_smoke import TOKENS, ForwardModel, encode, synthetic_records
from .protocol import masked_example


def masked_batch(records, seed, device):
    examples = [masked_example(record, seed) for record in records]
    inputs = encode([example[0] for example in examples]).to(device)
    targets = torch.full(inputs.shape, -100, dtype=torch.long, device=device)
    for row, (_, positions, labels) in enumerate(examples):
        targets[row, list(positions)] = targets.new_tensor([TOKENS[label] for label in labels])
    return inputs, targets


def step(model, optimizer, inputs, targets, arm):
    optimizer.zero_grad(set_to_none=True)
    logits, boundaries, log_probs = model(inputs, arm, sample_routes=True)
    losses = cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    counts = targets.ne(-100).sum(dim=1)
    token_loss = losses.sum() / counts.sum()
    objective = token_loss
    if log_probs is not None:
        cost = losses.detach().sum(dim=1) / counts.sum()
        baseline = (cost.sum() - cost) / (len(cost) - 1)
        objective = objective + ((cost - baseline) * log_probs).sum()
    objective.backward()
    grad = model.router.weight.grad
    if grad is not None and not torch.isfinite(grad).all():
        raise RuntimeError("Adaptive boundary gradient is non-finite")
    grad_norm = grad.norm().item() if grad is not None else None
    optimizer.step()
    return token_loss.detach().item() / math.log(2), grad_norm, [len(starts) for starts in boundaries]


def run_smoke(records, device):
    if len(records) < 2:
        raise ValueError("At least two records are needed for the leave-one-out baseline")
    report = {}
    for arm in ("adaptive", "fixed", "uncompressed"):
        torch.manual_seed(23)
        model = ForwardModel().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        original_router = model.router.weight.detach().clone()
        gradient_norms = []
        losses = []
        chunk_counts = []
        for mask_seed in (19, 29):
            inputs, targets = masked_batch(records, mask_seed, device)
            bpr, grad_norm, chunks = step(model, optimizer, inputs, targets, arm)
            losses.append(bpr)
            gradient_norms.append(grad_norm)
            chunk_counts.append(chunks)
        router_changed = not torch.equal(original_router, model.router.weight)
        if not all(math.isfinite(value) for value in losses) or router_changed != (arm == "adaptive"):
            raise RuntimeError(f"Unexpected training update in {arm}")
        if arm == "adaptive" and not any(norm > 0 for norm in gradient_norms):
            raise RuntimeError("No task gradient reached the adaptive router")
        report[arm] = dict(masked_training_bpr=losses, router_grad_norm=gradient_norms,
                           router_changed=router_changed, chunk_counts=chunk_counts)
    if report["fixed"]["chunk_counts"] != report["adaptive"]["chunk_counts"]:
        raise RuntimeError("Routing budgets diverged during training")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--yeast", action="store_true", help="Use only the training split of the fixed yeast fixture")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but no GPU is visible to PyTorch")
    torch.set_num_threads(1)
    records = synthetic_records()
    source = "synthetic"
    if args.yeast:
        from .yeast_smoke import fetch_fixture

        release, reviewed = fetch_fixture()
        records = [record for record in reviewed if record.split == "train"]
        source = f"UniProt {release}, yeast train split"
    report = run_smoke(records, args.device)
    print(json.dumps(dict(device=args.device, source=source, records=len(records), arms=report), indent=2))


if __name__ == "__main__":
    main()
