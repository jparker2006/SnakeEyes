"""The single seeded source of randomness for a game.

Determinism is a hard invariant: ``(seed, board, ordered actions)`` must reproduce
a byte-identical game. To make that robust, one master ``random.Random`` derives
*named, independent* sub-streams (seat order, the two deck shuffles, dice). Because
the streams are independent, adding a future consumer of one stream can never
perturb the historical output of another for a given seed.

Nothing else in the engine may consume entropy (no ``time``, ``uuid``, set/dict
ordering, or module-level ``random``); all randomness flows through here.
"""

from __future__ import annotations

import random


class SeededRNG:
    """Deterministic RNG with isolated named sub-streams."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        master = random.Random(seed)
        # Derive independent sub-streams. Each gets a fresh 64-bit seed from the
        # master so the streams never share state.
        self._seat = random.Random(master.getrandbits(64))
        self._chance = random.Random(master.getrandbits(64))
        self._cc = random.Random(master.getrandbits(64))
        self._dice = random.Random(master.getrandbits(64))

    def seat_order(self, n: int) -> list[int]:
        """Return a randomized seating of player ids ``0..n-1``."""
        order = list(range(n))
        self._seat.shuffle(order)
        return order

    def shuffle_chance(self, card_ids: list[str]) -> list[str]:
        ids = list(card_ids)
        self._chance.shuffle(ids)
        return ids

    def shuffle_cc(self, card_ids: list[str]) -> list[str]:
        ids = list(card_ids)
        self._cc.shuffle(ids)
        return ids

    def roll(self) -> tuple[int, int]:
        """Roll two six-sided dice."""
        return (self._dice.randint(1, 6), self._dice.randint(1, 6))
