"""Self-play smoke tests: games terminate, invariants hold, runs reproduce."""

from __future__ import annotations

import pytest
from snake_eyes.agents.heuristic_bot import HeuristicBot
from snake_eyes.agents.random_bot import RandomBot
from snake_eyes.engine.game import Game


def _heuristic_game(board, seed):
    return Game(board, [HeuristicBot(f"H{i}") for i in range(4)], seed=seed)


def _random_game(board, seed):
    return Game(board, [RandomBot(f"R{i}", seed=seed * 1000 + i) for i in range(4)], seed=seed)


@pytest.mark.parametrize("seed", range(8))
def test_heuristic_games_terminate(board, seed):
    res = _heuristic_game(board, seed).run()
    assert res.winner_id is not None
    assert res.rounds <= board.house_rules.max_rounds_backstop + 1


@pytest.mark.parametrize("seed", range(8))
def test_random_games_terminate(board, seed):
    res = _random_game(board, seed).run()
    assert res.winner_id is not None


def test_no_negative_cash_for_active_players(board):
    for seed in range(10):
        game = _heuristic_game(board, seed)
        game.run()
        for p in game.state.players:
            if not p.bankrupt:
                assert p.cash >= 0


def test_bots_make_no_illegal_attempts(board):
    game = _heuristic_game(board, 3)
    game.run()
    assert all(p.illegal_attempts == 0 for p in game.state.players)


def test_runs_are_reproducible(board):
    a = _heuristic_game(board, 11).run()
    b = _heuristic_game(board, 11).run()
    assert a.log_hash == b.log_hash


def test_house_and_hotel_supply_never_negative(board):
    for seed in range(10):
        game = _heuristic_game(board, seed)
        game.run()
        assert game.state.bank.houses_remaining >= 0
        assert game.state.bank.hotels_remaining >= 0
        assert game.state.bank.houses_remaining <= board.house_rules.house_limit
        assert game.state.bank.hotels_remaining <= board.house_rules.hotel_limit
