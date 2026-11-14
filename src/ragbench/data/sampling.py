"""Seeded sampling stratified by question type."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence


def stratified_sample[T](items: Sequence[T], n: int, key: Callable[[T], str], seed: int
                         ) -> list[T]:
    """Sample ``n`` items with each type's share proportional to its share of ``items``.

    Quotas use the largest-remainder method, so they always sum to ``n``. The result is
    shuffled, so any prefix (``question_limit``) is also a mix of types.
    """
    if n >= len(items):
        chosen = list(items)
    else:
        groups: dict[str, list[T]] = {}
        for item in items:
            groups.setdefault(key(item), []).append(item)
        names = sorted(groups)
        exact = {g: n * len(groups[g]) / len(items) for g in names}
        quota = {g: int(exact[g]) for g in names}
        by_remainder = sorted(names, key=lambda g: (-(exact[g] - quota[g]), g))
        for g in by_remainder[: n - sum(quota.values())]:
            quota[g] += 1
        rng = random.Random(seed)
        chosen = [x for g in names for x in rng.sample(groups[g], quota[g])]
    random.Random(seed).shuffle(chosen)
    return chosen
