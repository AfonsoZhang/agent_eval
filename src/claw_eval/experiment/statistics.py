"""Small deterministic statistical primitives for evaluation experiments."""
from __future__ import annotations

import math
import random
from collections.abc import Sequence


def wilson_interval(successes: int, total: int,
                    z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if total <= 0:
        raise ValueError("total must be positive")
    if successes < 0 or successes > total:
        raise ValueError("successes must be between zero and total")
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = (z / denominator) * math.sqrt(
        p * (1 - p) / total + z * z / (4 * total * total))
    return max(0.0, centre - margin), min(1.0, centre + margin)


def paired_bootstrap_delta(old: Sequence[float], new: Sequence[float],
                           samples: int = 10_000, seed: int = 0,
                           confidence: float = 0.95) -> tuple[float, float, float]:
    """Mean paired delta and percentile bootstrap confidence interval."""
    if len(old) != len(new) or not old:
        raise ValueError("old and new must be non-empty and equally sized")
    if samples <= 0:
        raise ValueError("samples must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    deltas = [float(n) - float(o) for o, n in zip(old, new)]
    rng = random.Random(seed)
    boot = sorted(
        sum(deltas[rng.randrange(len(deltas))] for _ in deltas) / len(deltas)
        for _ in range(samples)
    )
    tail = (1 - confidence) / 2
    lo = boot[max(0, min(samples - 1, math.floor(tail * samples)))]
    hi = boot[max(0, min(samples - 1, math.ceil((1 - tail) * samples) - 1))]
    return sum(deltas) / len(deltas), lo, hi


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Return FDR-adjusted p-values in the original input order."""
    if any(p < 0 or p > 1 for p in p_values):
        raise ValueError("p-values must be between zero and one")
    count = len(p_values)
    ranked = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * count
    running = 1.0
    for reverse_index in range(count - 1, -1, -1):
        original_index, p_value = ranked[reverse_index]
        rank = reverse_index + 1
        running = min(running, p_value * count / rank)
        adjusted[original_index] = min(1.0, running)
    return adjusted
