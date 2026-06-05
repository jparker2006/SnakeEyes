"""SQS(8) design validity + balanced-schedule properties."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import pytest
from snake_eyes.matchmaking import (
    build_schedule,
    games_per_model,
    pair_co_occurrence,
    position_tally,
    sqs8_blocks,
)

POOL = ["m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7"]


def test_sqs8_is_a_3_8_4_1_steiner_system():
    blocks = sqs8_blocks()
    assert len(blocks) == 14
    assert all(len(b) == 4 for b in blocks)
    assert len(set(blocks)) == 14  # distinct

    # Each of the 8 points appears in exactly 7 blocks.
    point_counts = Counter(p for b in blocks for p in b)
    assert set(point_counts.values()) == {7}

    # Every pair co-occurs in exactly 3 blocks (lambda_2 = 3).
    pair_counts = Counter(pair for b in blocks for pair in combinations(sorted(b), 2))
    assert len(pair_counts) == 28
    assert set(pair_counts.values()) == {3}

    # Every triple appears in exactly 1 block (lambda_3 = 1 -> Steiner quadruple).
    triple_counts = Counter(t for b in blocks for t in combinations(sorted(b), 3))
    assert len(triple_counts) == 56
    assert set(triple_counts.values()) == {1}


def test_schedule_requires_pool_of_eight():
    with pytest.raises(ValueError, match="exactly 8"):
        build_schedule(["a", "b", "c", "d"], 10, run_seed=0)


def test_one_cycle_is_exactly_balanced():
    sched = build_schedule(POOL, 14, run_seed=1)
    assert len(sched) == 14
    assert set(games_per_model(sched).values()) == {7}  # each model 7 of 14
    assert set(pair_co_occurrence(sched).values()) == {3}  # every pair 3x
    assert len(pair_co_occurrence(sched)) == 28  # all pairs met


def test_target_run_is_balanced_on_all_axes():
    sched = build_schedule(POOL, 420, run_seed=3)  # 30 cycles
    assert set(games_per_model(sched).values()) == {210}
    assert set(pair_co_occurrence(sched).values()) == {90}
    # Each model is within 1 game of even across the four turn positions.
    pos = position_tally(sched, POOL)
    assert all(max(v) - min(v) <= 1 for v in pos.values())


def test_schedule_is_deterministic():
    a = build_schedule(POOL, 200, run_seed=7)
    b = build_schedule(POOL, 200, run_seed=7)
    assert [p.ordered_models for p in a] == [p.ordered_models for p in b]
    assert [p.game_seed for p in a] == [p.game_seed for p in b]
    # Different run seeds give a different schedule.
    c = build_schedule(POOL, 200, run_seed=8)
    assert [p.ordered_models for p in a] != [p.ordered_models for p in c]


def test_each_lineup_is_four_distinct_pool_models():
    sched = build_schedule(POOL, 28, run_seed=2)
    poolset = set(POOL)
    for plan in sched:
        assert len(plan.ordered_models) == 4
        assert len(set(plan.ordered_models)) == 4
        assert set(plan.ordered_models) <= poolset
