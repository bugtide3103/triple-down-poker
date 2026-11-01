"""Process pool helpers: run a picklable fn(ranks, suits) over chunks of hands.

Functions sent to workers must live in a module (not in a notebook cell): on
Windows the workers are spawned and re-import them by name.
"""
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from .cards import rank_of, suit_of

_POOLS = {}


def _pool(workers):
    """One process pool per worker count, reused across calls (spawning re-imports
    numpy and rebuilds the score tables in every worker)."""
    if workers not in _POOLS:
        _POOLS[workers] = ProcessPoolExecutor(workers)
    return _POOLS[workers]


def map_chunks(fn, hands, workers=1, chunk=2000):
    """[fn(ranks, suits) for each chunk of hands (n, 13)], in order, optionally over processes."""
    ranks, suits = rank_of(hands), suit_of(hands)
    if workers <= 1 or len(hands) <= chunk:
        return [fn(ranks, suits)]
    ex = _pool(workers)
    try:
        futs = [ex.submit(fn, ranks[s:s + chunk], suits[s:s + chunk]) for s in range(0, len(hands), chunk)]
        return [f.result() for f in futs]
    except BrokenProcessPool:
        _POOLS.pop(workers, None)  # a dead worker poisons the pool; start fresh next call
        raise


def apply_rule(rule, hands, workers=1, chunk=2000):
    """Levels (n, 3) of rule applied to hands (n, 13), optionally over processes."""
    return np.concatenate(map_chunks(rule, hands, workers, chunk))
