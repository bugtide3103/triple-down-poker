"""Where each step's results live, plus small save/load helpers for the notebooks.

results/
  01_benchmark/  eq.npz, fp_rounds.csv, summary.json, fp.log
  02_search/     rule.pkl, rule.txt, regret_curve.csv, head_to_head.csv, regret_groups.csv,
                 summary.json, search_ckpt.pkl, search.log
  03_br_checks/  cdf_noise.csv, card_removal.json, summary.json, br_checks.log
  04_score/      summary.json, legs.csv, wins_k.csv, rule_share.csv, score.log

Set the environment variable TDP_RESULTS to write somewhere else (e.g. a smoke run).
"""
import json
import os
import pickle
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.environ.get("TDP_RESULTS") or os.path.join(ROOT, "results")
BENCHMARK, SEARCH, CHECKS, SCORE = "01_benchmark", "02_search", "03_br_checks", "04_score"

EQ_PATH = os.path.join(RESULTS, BENCHMARK, "eq.npz")
RULE_PATH = os.path.join(RESULTS, SEARCH, "rule.pkl")
# results of the earlier CLI pipeline, used when the notebooks have not produced their own yet
LEGACY_EQ = os.path.join(RESULTS, "eq.npz")
LEGACY_RULE = os.path.join(RESULTS, "rule.pkl")


def step_dir(step):
    path = os.path.join(RESULTS, step)
    os.makedirs(path, exist_ok=True)
    return path


FRONTS_CACHE = os.path.join(RESULTS, "fronts_cache")


def enable_fronts_cache(path=None):
    """Cache Pareto fronts on disk (results/fronts_cache/ by default): a pool with the
    same hands (same seed and size) is loaded instead of rebuilt. Delete the folder
    to free the space (~70 MB per 100k hands)."""
    from . import fronts
    fronts.CACHE_DIR = path or FRONTS_CACHE
    os.makedirs(fronts.CACHE_DIR, exist_ok=True)
    return fronts.CACHE_DIR


class Tee:
    """log(...) that prints and appends a timestamped line to a file, flushed at once."""

    def __init__(self, path):
        self.path = path

    def __call__(self, *args):
        msg = " ".join(str(a) for a in args)
        print(msg, flush=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write("".join(f"[{stamp}] {line}\n" for line in msg.split("\n")))


def _plain(x):
    """numpy scalars/arrays -> JSON-friendly Python values."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_plain(obj), f, indent=2, ensure_ascii=False)


def save_rule(rule, path=RULE_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(rule, f)
    with open(os.path.splitext(path)[0] + ".txt", "w", encoding="utf-8") as f:
        f.write(rule.describe() + "\n")


def load_rule():
    """(House Way, where it came from): Step 2's rule, else the legacy one, else a fallback."""
    for path in (RULE_PATH, LEGACY_RULE):
        if os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f), path
    from .rules import HouseWay, two_full_houses
    return HouseWay([two_full_houses(max_kicker=13)]), "fallback rule (run 02_search first)"


def load_eq():
    """(F_player_le, F_dealer_lt_avg, path) from Step 1 (or the legacy file); None if neither exists."""
    for path in (EQ_PATH, LEGACY_EQ):
        if os.path.exists(path):
            eq = np.load(path)
            return eq["F_player_le"], eq["F_dealer_lt_avg"], path
    return None
