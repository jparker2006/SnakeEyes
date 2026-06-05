"""Rotating-lineup matchmaking: pick 4 of the 8-model pool per game, balanced.

Balance has two axes, both controlled (not just averaged):

* **Which four play** — drawn from the Steiner quadruple system SQS(8), the 14
  affine planes of AG(3,2). Over one cycle of 14 games every model plays exactly 7
  and **every pair of models co-occurs exactly 3 times**, so opponent composition
  is balanced by construction. Tiling the cycle (with a seeded shuffle each cycle)
  scales to any N; balance is exact when N is a multiple of 14.
* **Where they sit** — each block's four models are assigned to turn-order
  positions 0–3 by the permutation that most evens a running position tally, so
  each model plays first/second/third/fourth roughly equally (Monopoly has a
  first-mover edge). This *is* the seat randomization — seeded, but balanced.

Everything is a pure function of ``(pool, n_games, run_seed)``, so a whole run —
schedule, per-game seeds, and (for mocks) per-game logs — reproduces exactly.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass
from itertools import permutations

POOL_SIZE = 8
SEATS = 4
CYCLE = 14  # |SQS(8)|: games per full balanced cycle


def _parity(x: int) -> int:
    return bin(x).count("1") & 1


def sqs8_blocks() -> list[tuple[int, ...]]:
    """The 14 blocks of SQS(8): affine planes ``{p in GF(2)^3 : p·n = c}``.

    Points are 0..7 (3-bit vectors); for each of the 7 nonzero normals ``n`` and
    each ``c in {0,1}`` the plane is a 4-element block. Returned in canonical
    (sorted) order so the base cycle is deterministic.
    """
    blocks = [
        tuple(p for p in range(8) if _parity(p & n) == c) for n in range(1, 8) for c in (0, 1)
    ]
    return sorted(blocks)


def _derive_game_seed(run_seed: int, game_index: int) -> int:
    """A stable, well-mixed per-game seed (no salted hash(), so it's reproducible)."""
    digest = hashlib.sha256(f"{run_seed}:{game_index}".encode()).hexdigest()
    return int(digest[:8], 16)


@dataclass(frozen=True, slots=True)
class GamePlan:
    game_index: int
    run_seed: int
    game_seed: int
    ordered_models: tuple[str, ...]  # model key at play position 0..3
    block: tuple[int, ...]  # pool indices chosen (for balance reporting)


def _balance_positions(
    models: list[str], position_counts: dict[str, list[int]], rng: random.Random
) -> list[str]:
    """Assign ``models`` to positions 0..3, evening each model's position tally."""
    best_score: int | None = None
    best: list[tuple[str, ...]] = []
    for perm in permutations(models):
        score = 0
        for pos, m in enumerate(perm):
            counts = position_counts[m][:]
            counts[pos] += 1
            score += max(counts) - min(counts)
        if best_score is None or score < best_score:
            best_score = score
            best = [perm]
        elif score == best_score:
            best.append(perm)
    return list(rng.choice(best))  # seeded tie-break


def build_schedule(pool: list[str], n_games: int, run_seed: int) -> list[GamePlan]:
    """Deterministic balanced schedule of ``n_games`` lineups over an 8-model pool."""
    if len(pool) != POOL_SIZE:
        raise ValueError(f"matchmaking needs exactly {POOL_SIZE} models, got {len(pool)}")
    rng = random.Random(run_seed)
    blocks = sqs8_blocks()
    position_counts: dict[str, list[int]] = {m: [0] * SEATS for m in pool}

    schedule: list[GamePlan] = []
    cycle: list[tuple[int, ...]] = []
    for game_index in range(n_games):
        if not cycle:
            cycle = blocks[:]
            rng.shuffle(cycle)
        block = cycle.pop()
        models = [pool[i] for i in block]
        ordered = _balance_positions(models, position_counts, rng)
        for pos, m in enumerate(ordered):
            position_counts[m][pos] += 1
        schedule.append(
            GamePlan(
                game_index=game_index,
                run_seed=run_seed,
                game_seed=_derive_game_seed(run_seed, game_index),
                ordered_models=tuple(ordered),
                block=tuple(block),
            )
        )
    return schedule


# --- Balance reporting (used by the runner and the tests) ---------------------


def games_per_model(schedule: list[GamePlan]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for plan in schedule:
        counts.update(plan.ordered_models)
    return counts


def pair_co_occurrence(schedule: list[GamePlan]) -> Counter[tuple[str, str]]:
    """How often each unordered pair of models shared a game."""
    counts: Counter[tuple[str, str]] = Counter()
    for plan in schedule:
        models = sorted(plan.ordered_models)
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                counts[(models[i], models[j])] += 1
    return counts


def position_tally(schedule: list[GamePlan], pool: list[str]) -> dict[str, list[int]]:
    tally: dict[str, list[int]] = {m: [0] * SEATS for m in pool}
    for plan in schedule:
        for pos, m in enumerate(plan.ordered_models):
            tally[m][pos] += 1
    return tally
