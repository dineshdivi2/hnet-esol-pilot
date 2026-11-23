"""Stage-two selection rules. Offline selectors are for sensitivity tests only."""

import math

import jax.numpy as jnp
import numpy as np

from .boundary_audit import lex

POLICIES = ("learned", "fixed", "random", "atom")


def prefix_atom_cuts(text):
    """Mark cuts inside atoms as each current byte arrives, including its value."""
    inside = np.zeros(len(text) + 1, dtype=bool)
    bracket = False
    previous = ""
    for i, char in enumerate(text, start=1):
        inside[i] = bracket or (previous, char) in (("C", "l"), ("B", "r"))
        if char == "[":
            bracket = True
        elif char == "]":
            bracket = False
        previous = char
    return inside


def validate_atom_cuts(text, observed):
    expected = {i + 1 for a, b, kind in lex(text) if kind == "atom" for i in range(a + 1, b)}
    if set(np.flatnonzero(observed)) != expected:
        raise ValueError(f"Streaming atom mask differs from the lexer for {text}")


def selector(name, inside, random_scores, parameter, offline=False):
    """Select among incoming stage-one boundaries in model-position order."""
    def select(probability, valid, starts):
        pos = jnp.arange(valid.shape[1])
        eligible = valid & (pos > 0)
        safe_start = jnp.maximum(starts, 0)
        internal = jnp.take_along_axis(inside, safe_start, axis=1)
        noise = jnp.take_along_axis(random_scores, safe_start, axis=1)
        if offline:
            length = eligible.sum(axis=1, keepdims=True)
            capacity = math.ceil(valid.shape[1] / 2)
            count = jnp.minimum(((probability >= 0.5) & eligible).sum(axis=1, keepdims=True),
                                capacity - 1)
            if name == "fixed":
                # Select i*(length+1)//(count+1), for i in [1, count], using 1-based ranks.
                slot = pos[None, :]
                selected = ((((slot + 1) * (count + 1) - 1) // (length + 1)) >
                            ((slot * (count + 1) - 1) // (length + 1)))
                return probability, selected & eligible
            score = noise if name == "random" else probability - 2 * internal
            order = jnp.argsort(-jnp.where(eligible, score, -jnp.inf), axis=1)
            rank = jnp.argsort(order, axis=1)
            return probability, eligible & (rank < count)
        if name == "fixed":
            # Integer arithmetic keeps the prefix clock stable at exact fractions.
            threshold = jnp.floor(parameter * 10000 + 0.5).astype(jnp.int32)
            selected = (pos * threshold // 10000) > ((pos - 1) * threshold // 10000)
            return jnp.broadcast_to(selected, probability.shape), selected
        if name == "random":
            selected = noise < parameter
            return selected, selected
        if name == "atom":
            probability = jnp.where(internal, 0.0, probability)
        return probability, (probability >= parameter) & (~internal if name == "atom" else True)

    return select
