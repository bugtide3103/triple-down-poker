"""Monte Carlo best response to a known, deterministic dealer House Way.

The player sees their own 13 cards, but not the dealer's 13 cards.
Dealer hands are sampled without replacement from the remaining 91 cards.
"""

from collections import Counter
import random

from Cards import create_deck
from Evaluator import evaluate_3card, evaluate_5card
from Arrangements import is_valid
from SkilledPlayer import optimize_player


def build_conditional_dealer_distributions(player_cards, house_way, num_samples=1000, seed=42):
    if len(player_cards) != 13:
        raise ValueError("Player must have exactly 13 cards")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    available = Counter(create_deck())
    available.subtract(player_cards)
    if any(count < 0 for count in available.values()):
        raise ValueError("Player hand contains cards not available in the two-deck shoe")

    remaining = list(available.elements())
    if len(remaining) != 91:
        raise ValueError("Expected 91 remaining cards")

    rng = random.Random(seed)
    distributions = [[], [], []]

    for _ in range(num_samples):
        dealer_cards = rng.sample(remaining, 13)
        arrangement = house_way(dealer_cards)
        if len(arrangement) != 3 or sorted(map(len, arrangement)) != [3, 5, 5] or len(arrangement[0]) != 3:
            raise ValueError("House Way must return 3, 5, 5 cards in order")
        if Counter(card for leg in arrangement for card in leg) != Counter(dealer_cards):
            raise ValueError("House Way arrangement does not use exactly the dealt cards")
        if not is_valid(*arrangement):
            raise ValueError("House Way returned an invalid arrangement")
        distributions[0].append(evaluate_3card(arrangement[0]))
        distributions[1].append(evaluate_5card(arrangement[1]))
        distributions[2].append(evaluate_5card(arrangement[2]))

    for scores in distributions:
        scores.sort()
    return distributions


def adaptive_best_response(player_cards, house_way, num_samples=1000, seed=42):
    distributions = build_conditional_dealer_distributions(
        player_cards, house_way, num_samples=num_samples, seed=seed
    )
    arrangement, estimated_player_legs = optimize_player(player_cards, distributions)
    return arrangement, estimated_player_legs


if __name__ == "__main__":
    from ManualHouseWayV3 import manual_house_way_v3

    rng = random.Random(2026)
    deck = create_deck()
    rng.shuffle(deck)
    player_cards = deck[:13]
    arrangement, estimated_wins = adaptive_best_response(
        player_cards, manual_house_way_v3, num_samples=20, seed=2027
    )
    print("Player cards:", player_cards)
    for i, leg in enumerate(arrangement, 1):
        print(f"Leg {i}: {leg}")
    print(f"Estimated player legs won: {estimated_wins:.4f}")
    print("Valid:", is_valid(*arrangement))
