# Triple Down Poker: Two Leading Dealer House Ways

This repository contains **two selected dealer policies** from our adaptive Triple Down Poker experiments. They optimize different reported outcomes. Both are experimental, and neither is proven superior under all opponent models.

## Selected versions

| Policy | Selection criterion | Match wins | Expected legs won | Per-leg win rates |
|---|---|---:|---:|---|
| **V20: Conditional Hybrid** | Highest observed match-win rate, tied with V24 but simpler | **48.7%** | 1.481 | 48.7%, 49.9%, 49.5% |
| **V22: Match Outcome** | Highest observed expected legs won | 48.4% | **1.485** | 49.4%, 49.9%, 49.2% |

These figures come from **separate 1,000-game main-benchmark runs**, where the evaluation player adapts independently to each policy. The observed difference is small relative to sampling uncertainty; this table is a selection by observed metrics, **not a statistically significant ranking**. V24 also recorded 48.7% match wins, but adds neural training without a demonstrated benefit.

## Game rules and metrics

The shoe has two standard 52-card decks. Dealer and player each receive 13 cards and arrange them into **three legs of 3, 5, and 5 cards**, in nondecreasing hand-strength order. The dealer wins tied legs. The dealer wins a match by winning at least two legs.

Let `W` be the number of legs the dealer wins in one match, from 0 to 3:

- **Match-win rate:** `P(W >= 2) = P(W = 2) + P(W = 3)`.
- **Expected legs:** `E[W] = P(W = 1) + 2 P(W = 2) + 3 P(W = 3)`.
- **Per-leg win rate:** probability of winning each of the three positions.

## Methods

### V20: Conditional Hybrid (best observed match-win rate)

`ManualHouseWayV20.py` implements `CrossValidatedSelector`. Its pipeline:

1. Generate initial legal arrangements from earlier match-aware rules and the **conditional solver** (`ConditionalCandidate.py`, `ConditionalSolver.py`, and `conditional_checkpoint.npz`). The pretrained solver supplies a card-removal-aware candidate.
2. Build an opponent population by estimating best responses to several prior dealer strategies (`TrainV20.py`).
3. Explore additional legal arrangements using one-card and two-card swaps, with beam-search limits to control runtime.
4. Score each candidate against the opponent population, balancing estimated match-win rate and expected legs, including a worst-opponent term.
5. Use disjoint proxy sample subsets for proposal and acceptance, requiring improvements under configured thresholds before replacing the fallback arrangement.

The proxy validation samples influence final selection, so **they are not an independent test set**. The benchmark trains a fresh adaptive evaluation player.

### V22: Match Outcome (best observed expected legs)

`ManualHouseWayV22.py` extends V20's search and acceptance framework with **joint match-outcome scoring**. Rather than combining independent marginal leg-win rates, it evaluates each complete opponent arrangement and estimates the probabilities `p0, p1, p2, p3` of winning exactly 0, 1, 2, or 3 legs.

For each opponent population member, V22 scores an arrangement using:

```text
match = p2 + p3
legs_normalized = (p1 + 2*p2 + 3*p3)/3
objective = alpha*match + (1-alpha)*legs_normalized
            + conversion_weight*(p2-p1) + sweep_weight*p3
```

Defaults in `BenchmarkV22.py` include `alpha=0.8`, `conversion_weight=0.08`, and `sweep_weight=0.02`. The conversion term favors two-leg results over one-leg results; the sweep term modestly rewards three-leg wins. Scores are aggregated across the opponent pool, including a worst-case component. These are **heuristic proxy objectives**, not guarantees of better real-game results.

## Reproduce the main benchmark

Use Python 3.11+ in the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**V20 only (match-win leader):**

```powershell
python -u BenchmarkV20.py --games 1000 --cdf 5000 --train-cdf 2000 --train-player 500 --refine-rounds 1 --workers 8
```

**V22 only (expected-leg leader):**

```powershell
python -u BenchmarkV22.py --games 1000 --cdf 5000 --train-cdf 2000 --train-player 500 --refine-rounds 1 --workers 8
```

Both commands use the benchmark's default seed 7 and build the adaptive opponent pool before evaluation. CPU multiprocessing is used for the combinatorial search; CUDA is not required.

For the separate conditional adaptive-player evaluation, `BenchmarkV20Our.py` and `BenchmarkV22Our.py` are also included. **Do not mix those numbers with the main benchmark table**, since the protocols differ.

## Research interpretation and limitations

- Main benchmark: 1,000 matches per policy, each evaluated against its own adapting opponent. This is not a paired comparison against one fixed opponent.
- V20 and V22 differ by **0.3 percentage points** in match wins and **0.004 legs** in expected value. These differences are not established as statistically significant.
- The largest reported conditional-adaptive benchmark is for V13 (500 matches, 49.4% wins and 1.472 expected legs), under a **different evaluation protocol**.
- Neither selected policy has demonstrated the aspirational targets of >50% match wins and >1.5 expected legs on the main benchmark.
- The pretrained checkpoint originated from a teammate's separate solver. Confirm the original contributor is properly credited, and obtain permission and verify licensing before publishing it, particularly in a public repository.

## Source organization

- `ManualHouseWayV20.py`, `ManualHouseWayV22.py`: the two selected policies.
- `TrainV20.py`, `TrainV22.py`: opponent-pool construction and selector setup.
- `BenchmarkV20.py`, `BenchmarkV22.py`: **single-policy** main benchmarks.
- `BenchmarkV20Our.py`, `BenchmarkV22Our.py`: alternative adaptive benchmark scripts.
- `ConditionalSolver.py`, `ConditionalCandidate.py`, `conditional_checkpoint.npz`: teammate solver integration.
- `tdp/`, `Cards.py`, `Evaluator.py`, `Arrangements.py`: game and evaluation utilities.
- Earlier `ManualHouseWayV*.py` files are included **only where required as imported dependencies** for V20/V22.

## Next experiments

Run a larger, paired evaluation with independent adaptation and confidence intervals; test the effect of conditional candidate generation and match-outcome reranking separately; and profile candidate-search runtime before changing algorithms.
