"""Causal byte Transformer and static-shape hierarchical routing for JAX."""

import math

import jax
import jax.numpy as jnp

from .corpus import BOS, EOS, VOCAB

PAD = VOCAB


def initialize(seed, width, stages, learned):
    """Match the number and width of Transformer blocks across variants."""
    keys = iter(jax.random.split(jax.random.PRNGKey(seed), 26))

    def weight(rows, cols):
        return jax.random.normal(next(keys), (rows, cols)) / math.sqrt(rows)

    return {
        "embedding": weight(VOCAB + 1, width),
        "blocks": tuple(
            (weight(width, width * 3), weight(width, width),
             weight(width, width * 2), weight(width * 2, width))
            for _ in range(5)
        ),
        "head": weight(width, VOCAB),
        "routers": tuple(
            (weight(width, width), weight(width, width)) for _ in range(stages)
        ) if learned else (),
    }


def normalize(x):
    return x * jax.lax.rsqrt(jnp.mean(x ** 2, axis=-1, keepdims=True) + 1e-5)


def block(x, valid, weights):
    qkv, out, up, down = weights
    length, width = x.shape[1:]
    q, k, v = jnp.split(normalize(x) @ qkv, 3, axis=-1)

    def heads(y):
        return y.reshape(y.shape[0], length, 4, width // 4).transpose(0, 2, 1, 3)

    q, k, v = map(heads, (q, k, v))
    causal = jnp.arange(length)[:, None] >= jnp.arange(length)[None, :]
    allowed = causal[None, None] & valid[:, None, None, :]
    scores = (q @ k.swapaxes(-1, -2)) / math.sqrt(width // 4)
    context = jax.nn.softmax(jnp.where(allowed, scores, -1e9), axis=-1) @ v
    x = x + context.transpose(0, 2, 1, 3).reshape(x.shape) @ out
    return x + jax.nn.gelu(normalize(x) @ up) @ down


def route(x, valid, starts, ratio, weights, select=None):
    """Keep causal boundary states in a bounded prefix of static slots."""
    length = x.shape[1]
    capacity = min(length, math.ceil(1.5 * length / ratio))
    positions = jnp.arange(length)
    first = valid & (positions == 0)
    if weights is None:
        probability = jnp.broadcast_to(positions % ratio == 0, valid.shape)
    else:
        q, k = normalize(x) @ weights[0], normalize(x) @ weights[1]
        q = q * jax.lax.rsqrt(jnp.sum(q ** 2, axis=-1, keepdims=True) + 1e-6)
        k = k * jax.lax.rsqrt(jnp.sum(k ** 2, axis=-1, keepdims=True) + 1e-6)
        similarity = jnp.sum(q[:, :-1] * k[:, 1:], axis=-1)
        probability = jnp.pad((1 - similarity) / 2, ((0, 0), (1, 0)))
    if select is None:
        selected = probability >= 0.5
    else:
        probability, selected = select(probability, valid, starts)
    proposal = valid & (first | selected)
    rank = jnp.cumsum(proposal, axis=1) - 1
    kept = proposal & (rank < capacity)
    slot = jnp.clip(rank, 0, capacity - 1)
    rows = jnp.arange(x.shape[0])[:, None]
    indices = jnp.where(kept, slot, capacity)
    soft = probability.astype(x.dtype)
    grouped = jnp.zeros((x.shape[0], capacity, x.shape[-1]), x.dtype)
    grouped = grouped.at[rows, indices].set(x, mode="drop")
    compressed_starts = jnp.full((x.shape[0], capacity), -1, starts.dtype)
    compressed_starts = compressed_starts.at[rows, indices].set(starts, mode="drop")
    compressed_valid = compressed_starts >= 0
    eligible = valid & ~first
    # Identity in the forward pass. The expanded context carries a straight-
    # through gradient to the router even at an unselected position.
    gate = 1 + (soft - jax.lax.stop_gradient(soft)) * eligible
    denominator = jnp.maximum(eligible.sum(), 1)
    soft_rate = (soft * eligible).sum() / denominator
    hard_rate = (kept & eligible).sum() / denominator
    rate = soft_rate + jax.lax.stop_gradient(hard_rate - soft_rate)
    penalty = (rate - 1 / ratio) ** 2 if weights is not None else jnp.asarray(0.0)
    overflow = (proposal & ~kept).sum()
    return grouped, compressed_valid, compressed_starts, slot, gate, penalty, overflow


def forward(params, inputs, ratios, learned, stage_two_selection=None, *, stage_one_selection=None):
    valid = inputs != PAD
    starts = jnp.broadcast_to(jnp.arange(inputs.shape[1]), inputs.shape)
    x = params["embedding"][inputs]
    width = x.shape[-1]
    frequencies = 10000 ** (-jnp.arange(0, width, 2) / width)
    phase = starts[..., None] * frequencies
    x = x + jnp.concatenate((jnp.sin(phase), jnp.cos(phase)), axis=-1)
    blocks = params["blocks"]
    skips, offsets, overflows = [], [], []
    penalty = jnp.asarray(0.0)
    for stage, ratio in enumerate(ratios):
        x = block(x, valid, blocks[stage])
        weights = params["routers"][stage] if learned else None
        selector = (stage_one_selection if stage == 0 else
                    stage_two_selection if stage == 1 else None)
        grouped, grouped_valid, starts, slot, gate, budget, overflow = route(
            x, valid, starts, ratio, weights, selector
        )
        skips.append((x, valid, slot, gate))
        offsets.append(starts)
        overflows.append(overflow)
        penalty = penalty + budget
        x, valid = grouped, grouped_valid
    for index in range(len(ratios), len(blocks) - len(ratios)):
        x = block(x, valid, blocks[index])
    for depth, (skip, valid, slot, gate) in enumerate(reversed(skips)):
        context = jnp.take_along_axis(x, slot[..., None], axis=1)
        x = block(skip + context * gate[..., None], valid, blocks[len(blocks) - len(ratios) + depth])
    return normalize(x) @ params["head"], penalty, tuple(offsets), tuple(overflows)


def objective(params, inputs, targets, ratios, learned, budget_weight):
    logits, penalty, offsets, overflows = forward(params, inputs, ratios, learned)
    selected = jnp.take_along_axis(jax.nn.log_softmax(logits), targets[..., None], axis=-1)[..., 0]
    byte = (targets != EOS) & (inputs != PAD)
    valid = inputs != PAD
    nats = -jnp.where(byte, selected, 0).sum()
    loss = -jnp.where(valid, selected, 0).sum() / jnp.maximum(valid.sum(), 1)
    return loss + budget_weight * penalty, (nats, byte.sum(), offsets, overflows)
