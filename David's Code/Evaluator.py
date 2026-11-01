
from collections import Counter
from Cards import rank_value


def evaluate_3card(hand):
    if len(hand) != 3:
        raise ValueError("Hand must contain 3 cards")

    ranks = [rank_value(card[0]) for card in hand]
    counts = Counter(ranks)

    if 3 in counts.values():
        trip_rank = next(
            rank for rank, count in counts.items()
            if count == 3
        )
        return (3, trip_rank)

    if 2 in counts.values():
        pair_rank = next(
            rank for rank, count in counts.items()
            if count == 2
        )
        kicker = next(
            rank for rank, count in counts.items()
            if count == 1
        )
        return (1, pair_rank, kicker)

    return (0, *sorted(ranks, reverse=True))


def evaluate_5card(hand):
    if len(hand) != 5:
        raise ValueError("Hand must contain 5 cards")

    ranks = [rank_value(card[0]) for card in hand]
    suits = [card[1] for card in hand]
    counts = Counter(ranks)

    sorted_ranks = sorted(ranks, reverse=True)
    unique = sorted(set(ranks))

    flush = len(set(suits)) == 1

    straight_high = 0

    if len(unique) == 5:
        if unique[-1] - unique[0] == 4:
            straight_high = unique[-1]
        elif unique == [2, 3, 4, 5, 14]:
            straight_high = 5

    groups = sorted(
        ((count, rank) for rank, count in counts.items()),
        reverse=True
    )

    if flush and set(ranks) == {10, 11, 12, 13, 14}:
        return (10, 14)

    if 5 in counts.values():
        return (9, groups[0][1])

    if flush and straight_high:
        return (8, straight_high)

    if 4 in counts.values():
        four_rank = next(
            rank for rank, count in counts.items()
            if count == 4
        )
        kicker = next(
            rank for rank, count in counts.items()
            if count == 1
        )
        return (7, four_rank, kicker)

    if sorted(counts.values()) == [2, 3]:
        trip_rank = next(
            rank for rank, count in counts.items()
            if count == 3
        )
        pair_rank = next(
            rank for rank, count in counts.items()
            if count == 2
        )
        return (6, trip_rank, pair_rank)

    if flush:
        return (5, *sorted_ranks)

    if straight_high:
        return (4, straight_high)

    if 3 in counts.values():
        trip_rank = next(
            rank for rank, count in counts.items()
            if count == 3
        )
        kickers = sorted(
            (rank for rank, count in counts.items()
             if count == 1),
            reverse=True
        )
        return (3, trip_rank, *kickers)

    pairs = sorted(
        (rank for rank, count in counts.items()
         if count == 2),
        reverse=True
    )

    if len(pairs) == 2:
        kicker = next(
            rank for rank, count in counts.items()
            if count == 1
        )
        return (2, pairs[0], pairs[1], kicker)

    if len(pairs) == 1:
        kickers = sorted(
            (rank for rank, count in counts.items()
             if count == 1),
            reverse=True
        )
        return (1, pairs[0], *kickers)

    return (0, *sorted_ranks)
