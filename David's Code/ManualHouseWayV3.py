
from itertools import combinations

from Cards import rank_value
from Evaluator import evaluate_3card, evaluate_5card
from Arrangements import is_valid


SUIT_ORDER = {
    "S": 0,
    "H": 1,
    "D": 2,
    "C": 3
}


def card_key(card):
    return (
        -rank_value(card[0]),
        SUIT_ORDER[card[1]]
    )


def sorted_cards(cards):
    return sorted(cards, key=card_key)


def remove_cards(cards, selected):
    remaining = list(cards)

    for card in selected:
        remaining.remove(card)

    return remaining


def unique_hands(hands):
    seen = set()
    result = []

    for hand in hands:
        hand = sorted_cards(hand)
        key = tuple(hand)

        if key not in seen:
            seen.add(key)
            result.append(hand)

    return result


def get_leg3_candidates(cards):
    candidates = []

    for hand in combinations(cards, 5):
        candidates.append(list(hand))

    candidates = unique_hands(candidates)

    candidates.sort(
        key=evaluate_5card,
        reverse=True
    )

    # Keep the 12 strongest hands.
    selected = candidates[:12]

    # Also retain some category diversity.
    seen_categories = {
        evaluate_5card(hand)[0]
        for hand in selected
    }

    for hand in candidates[12:]:
        category = evaluate_5card(hand)[0]

        if category not in seen_categories:
            selected.append(hand)
            seen_categories.add(category)

        if len(selected) >= 20:
            break

    return selected


def get_leg1_candidates(cards):
    candidates = []

    for hand in combinations(cards, 3):
        candidates.append(list(hand))

    candidates = unique_hands(candidates)

    pairs = [
        hand for hand in candidates
        if evaluate_3card(hand)[0] == 1
    ]

    high_cards = [
        hand for hand in candidates
        if evaluate_3card(hand)[0] == 0
    ]

    trips = [
        hand for hand in candidates
        if evaluate_3card(hand)[0] == 3
    ]

    pairs.sort(
        key=evaluate_3card,
        reverse=True
    )

    high_cards.sort(
        key=evaluate_3card,
        reverse=True
    )

    trips.sort(
        key=evaluate_3card,
        reverse=True
    )

    selected = []

    # Strongest and weakest pairs.
    selected.extend(pairs[:8])
    selected.extend(pairs[-4:])

    # High-card alternatives.
    selected.extend(high_cards[:4])
    selected.extend(high_cards[-4:])

    # Trips when available.
    selected.extend(trips[:4])

    return unique_hands(selected)


def arrangement_priority(leg1, leg2, leg3):
    s1 = evaluate_3card(leg1)
    s2 = evaluate_5card(leg2)
    s3 = evaluate_5card(leg3)

    # V3.1: Balance Leg 1 and Leg 2.
    # Leg 3 still matters, but has lower weight.
    score = (
        2.0 * s1[0]
        + 2.0 * s2[0]
        + 1.0 * s3[0]
    )

    # Deterministic tie-breaking.
    return (
        score,
        s1,
        s2,
        s3
    )


def manual_house_way_v3(cards):
    if len(cards) != 13:
        raise ValueError("Expected exactly 13 cards")

    # Canonical ordering ensures deterministic behavior.
    cards = sorted_cards(cards)

    best = None
    best_priority = None

    leg3_candidates = get_leg3_candidates(cards)

    for leg3 in leg3_candidates:
        remaining = remove_cards(cards, leg3)

        leg1_candidates = get_leg1_candidates(remaining)

        for leg1 in leg1_candidates:
            leg2 = remove_cards(remaining, leg1)

            if len(leg2) != 5:
                continue

            if not is_valid(leg1, leg2, leg3):
                continue

            priority = arrangement_priority(
                leg1,
                leg2,
                leg3
            )

            if (
                best_priority is None
                or priority > best_priority
            ):
                best_priority = priority

                best = (
                    sorted_cards(leg1),
                    sorted_cards(leg2),
                    sorted_cards(leg3)
                )

    if best is None:
        raise RuntimeError(
            "Manual House Way V3 found no valid arrangement"
        )

    return best
