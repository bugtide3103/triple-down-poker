"""Cards of the 104-card shoe (two 52-card decks).

A card is an int 0..103: copy * 52 + suit * 13 + (rank - 2), rank 2..14 (A = 14).
"""
import numpy as np

DECK_SIZE = 104
HAND_SIZE = 13
MAX_PLAYERS = 5      # a dealer plays 1..5 players; 6 hands = 78 of the 104 cards
RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "shdc"


def rank_of(cards):
    return np.asarray(cards) % 13 + 2


def suit_of(cards):
    return (np.asarray(cards) // 13) % 4


def deal(rng, n, hands_per_deal=1, chunk=50_000):
    """Shuffle n fresh shoes; return (n, hands_per_deal, 13) card ids.

    Shoes are shuffled `chunk` at a time so memory stays ~chunk * 104 floats
    instead of n * 104; the random stream (and so the result) is the same.
    """
    k = HAND_SIZE * hands_per_deal
    out = np.empty((n, k), dtype=np.int64)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        out[s:e] = rng.random((e - s, DECK_SIZE)).argsort(axis=1)[:, :k]
    return out.reshape(n, hands_per_deal, HAND_SIZE)


def check_players(n_players):
    """n_players must be an int in 1..MAX_PLAYERS."""
    if isinstance(n_players, bool) or not isinstance(n_players, (int, np.integer))             or not 1 <= n_players <= MAX_PLAYERS:
        raise ValueError(f"n_players must be an integer from 1 to {MAX_PLAYERS}, got {n_players!r}")
    return int(n_players)


def deal_table(rng, n, n_players=1, chunk=50_000):
    """n games at one table: the dealer and n_players players, all dealt from one shoe.

    Returns dealer hands (n, 13) and player hands (n, n_players, 13). Each player
    plays the dealer on his own (legs are scored dealer vs that player only); the
    others only matter through the cards they take from the shoe. With
    n_players=1 this is exactly deal(rng, n, 2), so one-player results are unchanged.
    """
    k = check_players(n_players)
    games = deal(rng, n, 1 + k, chunk)
    return games[:, 0], games[:, 1:]


def parse(text):
    """'As Kd Kd 7c' -> card ids; a repeated card uses the second copy (at most two)."""
    out = []
    for tok in text.split():
        if len(tok) != 2 or tok[0].upper() not in RANK_CHARS or tok[1].lower() not in SUIT_CHARS:
            raise ValueError(f"bad card {tok!r} (use e.g. As, Td, 2c)")
        c = SUIT_CHARS.index(tok[1].lower()) * 13 + RANK_CHARS.index(tok[0].upper())
        if c in out:
            c += 52
            if c in out:
                raise ValueError(f"{tok} appears more than twice; the shoe has two copies")
        out.append(c)
    return np.array(out)


def fmt(cards):
    cards = sorted(np.asarray(cards).tolist(), key=lambda c: (-(c % 13), (c // 13) % 4))
    return " ".join(RANK_CHARS[c % 13] + SUIT_CHARS[(c // 13) % 4] for c in cards)
