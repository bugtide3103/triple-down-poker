from itertools import product

RANKS = "23456789TJQKA"
SUITS = "SHDC"

def create_deck():
    # Two identical standard decks
    return [
        (rank, suit)
        for _ in range(2)
        for rank, suit in product(RANKS, SUITS)
    ]

def rank_value(rank):
    return RANKS.index(rank) + 2


if __name__ == "__main__":
    deck = create_deck()

    print("Number of cards:", len(deck))
    print("Number of aces of spades:", deck.count(("A", "S")))
