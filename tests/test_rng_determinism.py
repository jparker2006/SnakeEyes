"""RNG sub-stream isolation and full-game replay determinism."""

from __future__ import annotations

from snake_eyes.agents.heuristic_bot import HeuristicBot
from snake_eyes.engine.game import Game
from snake_eyes.engine.rng import SeededRNG


def test_same_seed_same_dice():
    a = SeededRNG(123)
    b = SeededRNG(123)
    assert [a.roll() for _ in range(20)] == [b.roll() for _ in range(20)]


def test_same_seed_same_shuffle_and_seats():
    a = SeededRNG(7)
    b = SeededRNG(7)
    ids = [f"c{i}" for i in range(16)]
    assert a.shuffle_chance(list(ids)) == b.shuffle_chance(list(ids))
    assert a.seat_order(4) == b.seat_order(4)


def test_substream_isolation():
    # Consuming extra dice must not change the (independent) shuffle stream.
    a = SeededRNG(99)
    for _ in range(50):
        a.roll()
    b = SeededRNG(99)
    ids = [f"c{i}" for i in range(16)]
    assert a.shuffle_chance(list(ids)) == b.shuffle_chance(list(ids))


def _heur_game(board, seed):
    return Game(board, [HeuristicBot(f"H{i}") for i in range(4)], seed=seed)


def test_full_game_replay_identical(board):
    r1 = _heur_game(board, 7).run()
    r2 = _heur_game(board, 7).run()
    assert r1.log_hash == r2.log_hash
    assert r1.winner_id == r2.winner_id
    assert r1.rounds == r2.rounds
    assert r1.net_worths == r2.net_worths


def test_different_seed_diverges(board):
    assert _heur_game(board, 7).run().log_hash != _heur_game(board, 8).run().log_hash


def test_seat_order_reproducible_from_seed(board):
    g1 = _heur_game(board, 55)
    g2 = _heur_game(board, 55)
    assert g1.state.turn_order == g2.state.turn_order
