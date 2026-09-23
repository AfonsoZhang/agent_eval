"""Small deterministic statistical primitives for evaluation experiments."""
from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any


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


def cluster_paired_bootstrap(deltas_by_cluster: Mapping[str, Sequence[float]],
                             samples: int = 2000, seed: int = 20260920,
                             confidence: float = 0.95) -> dict[str, Any]:
    """Paired, cluster-resampled bootstrap over per-cluster deltas.

    ``deltas_by_cluster`` maps a cluster id (e.g. persona/script) to the list
    of paired (new - old) deltas observed within that cluster. Each bootstrap
    replicate resamples clusters **with replacement** (one draw per observed
    cluster) and pools every delta belonging to the drawn clusters into a
    single statistic: the mean of that pooled list. This keeps the resampling
    unit at the cluster level (respecting within-cluster correlation) while
    still weighting the final statistic by the number of pairs, matching how
    the point estimate (the pooled mean over all pairs) is computed.

    Returns a dict with ``point`` (pooled mean over all pairs), ``ci_low``,
    ``ci_high`` (percentile bootstrap CI, same indexing convention as
    :func:`paired_bootstrap_delta`), ``p_value`` (two-sided, via the
    null-shifted method — ``None`` when the bootstrap distribution is
    degenerate), ``n_pairs``, ``n_clusters`` and ``degenerate``.
    """
    if not deltas_by_cluster:
        raise ValueError("deltas_by_cluster must be non-empty")
    if samples <= 0:
        raise ValueError("samples must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")

    clusters = list(deltas_by_cluster.keys())
    cluster_deltas = [list(deltas_by_cluster[c]) for c in clusters]
    all_deltas = [d for group in cluster_deltas for d in group]
    if not all_deltas:
        raise ValueError("deltas_by_cluster must contain at least one delta")

    n_pairs = len(all_deltas)
    n_clusters = len(clusters)
    point = sum(all_deltas) / n_pairs

    rng = random.Random(seed)
    boot_stats: list[float] = []
    for _ in range(samples):
        pooled: list[float] = []
        for _ in range(n_clusters):
            pooled.extend(cluster_deltas[rng.randrange(n_clusters)])
        boot_stats.append(sum(pooled) / len(pooled) if pooled else 0.0)

    boot_sorted = sorted(boot_stats)
    tail = (1 - confidence) / 2
    lo = boot_sorted[max(0, min(samples - 1, math.floor(tail * samples)))]
    hi = boot_sorted[max(0, min(samples - 1, math.ceil((1 - tail) * samples) - 1))]

    degenerate = all(abs(s - boot_stats[0]) < 1e-12 for s in boot_stats)
    if degenerate:
        p_value = None
    else:
        count = sum(1 for s in boot_stats if abs(s - point) >= abs(point))
        p_value = (1 + count) / (samples + 1)

    return {
        "point": point,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": p_value,
        "n_pairs": n_pairs,
        "n_clusters": n_clusters,
        "degenerate": degenerate,
    }


def sign_test_p(n_positive: int, n_negative: int) -> float | None:
    """Exact two-sided sign test p-value (H0: P(positive) = 0.5).

    Ties (zero deltas) must already be dropped by the caller. Returns ``None``
    when there is no non-tied pair. This is a *supplementary* statistic for
    zero-variance cases where the cluster bootstrap is degenerate: it treats
    every pair as independent and therefore ignores within-cluster
    correlation, so it must not be reported as the primary significance test.
    """
    if n_positive < 0 or n_negative < 0:
        raise ValueError("counts must be non-negative")
    total = n_positive + n_negative
    if total == 0:
        return None
    smaller = min(n_positive, n_negative)
    tail = sum(math.comb(total, i) for i in range(smaller + 1))
    return min(1.0, 2 * tail / (2 ** total))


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
