"""Small dependency-free statistics helpers (binomial tests, Wilson CI, cluster bootstrap, clustered sign test)."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Callable, Hashable, Sequence, TypeVar

T = TypeVar("T")


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (center - half, center + half)


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_two_sided_p(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial test (sum of outcomes no more likely than the observed one)."""
    if n == 0:
        return float("nan")
    obs = _log_binom_pmf(k, n, p)
    total = 0.0
    for i in range(n + 1):
        lp = _log_binom_pmf(i, n, p)
        if lp <= obs + 1e-9:
            total += math.exp(lp)
    return min(1.0, total)


def cluster_bootstrap(
    items: Sequence[T],
    cluster: Callable[[T], Hashable],
    stat: Callable[[list[T]], float],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Percentile CI for stat(items), resampling whole clusters (e.g. users) with replacement."""
    groups: dict[Hashable, list[T]] = defaultdict(list)
    for it in items:
        groups[cluster(it)].append(it)
    keys = list(groups)
    rng = random.Random(seed)
    point = stat(list(items))
    draws = []
    for _ in range(n_boot):
        sample: list[T] = []
        for _k in range(len(keys)):
            sample.extend(groups[keys[rng.randrange(len(keys))]])
        v = stat(sample)
        if not math.isnan(v):
            draws.append(v)
    draws.sort()
    if not draws:
        return point, float("nan"), float("nan")
    lo = draws[int(math.floor(alpha / 2 * len(draws)))]
    hi = draws[min(len(draws) - 1, int(math.ceil((1 - alpha / 2) * len(draws))) - 1)]
    return point, lo, hi


def cluster_bootstrap_p(
    items: Sequence[T],
    cluster: Callable[[T], Hashable],
    stat: Callable[[list[T]], float],
    null: float = 0.0,
    n_boot: int = 1000,
    seed: int = 0,
) -> float:
    """Two-sided percentile-bootstrap p-value for H0: stat = null, resampling whole clusters.

    p = 2 * min(share of draws <= null, share of draws >= null), floored at 1/n_boot.
    """
    groups: dict[Hashable, list[T]] = defaultdict(list)
    for it in items:
        groups[cluster(it)].append(it)
    keys = list(groups)
    rng = random.Random(seed)
    below = above = total = 0
    for _ in range(n_boot):
        sample: list[T] = []
        for _k in range(len(keys)):
            sample.extend(groups[keys[rng.randrange(len(keys))]])
        v = stat(sample)
        if math.isnan(v):
            continue
        total += 1
        below += int(v <= null)
        above += int(v >= null)
    if not total:
        return float("nan")
    return min(1.0, max(1.0 / total, 2.0 * min(below, above) / total))


def clustered_sign_test(hits: Sequence[bool], clusters: Sequence[Hashable]) -> dict[str, float]:
    """Sign test that allows dependence within clusters (users).

    Each cluster u contributes s_u = (#hits - #misses). Under H0 (rate 1/2 and each cluster's outcomes
    symmetric under a joint flip) T = sum_u s_u has mean 0 and variance sum_u s_u^2 given |s_u|; this
    is the normal approximation of the cluster-level sign-flip randomization test.
    """
    s: dict[Hashable, int] = defaultdict(int)
    for h, c in zip(hits, clusters):
        s[c] += 1 if h else -1
    t = sum(s.values())
    v = sum(x * x for x in s.values())
    if v == 0:
        return {"z": float("nan"), "p": float("nan"), "n_clusters": len(s)}
    z = t / math.sqrt(v)
    return {"z": z, "p": math.erfc(abs(z) / math.sqrt(2)), "n_clusters": len(s)}
