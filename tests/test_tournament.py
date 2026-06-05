"""Tournament wiring: turn_order injection, GAME_META logging, mock reproducibility."""

from __future__ import annotations

import pytest
from snake_eyes.agents.llm_agent import LLMAgent
from snake_eyes.agents.providers.mock import MockProvider
from snake_eyes.engine.events import EventType, canonical_log_hash
from snake_eyes.engine.game import Game
from snake_eyes.matchmaking import build_schedule

from tests.conftest import PassiveAgent

POOL = ["m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7"]


def _mock_tournament_hashes(board, n_games: int, run_seed: int) -> list[str]:
    hashes = []
    for plan in build_schedule(POOL, n_games, run_seed):
        agents = [LLMAgent(plan.ordered_models[i], MockProvider(i), seat=i) for i in range(4)]
        game = Game(
            board,
            agents,
            seed=plan.game_seed,
            turn_order=[0, 1, 2, 3],
            metadata={"game_index": plan.game_index, "lineup": list(plan.ordered_models)},
        )
        game.run()
        hashes.append(canonical_log_hash(game.state.event_log))
    return hashes


def test_mock_tournament_is_byte_reproducible(board):
    assert _mock_tournament_hashes(board, 6, run_seed=1) == _mock_tournament_hashes(board, 6, 1)


def test_turn_order_injection_is_authoritative(board):
    game = Game(board, [PassiveAgent(f"P{i}") for i in range(4)], seed=0, turn_order=[3, 2, 1, 0])
    assert game.state.turn_order == [3, 2, 1, 0]
    start = next(e for e in game.state.event_log if e.type is EventType.GAME_START)
    assert start.data["turn_order"] == [3, 2, 1, 0]


def test_invalid_turn_order_rejected(board):
    with pytest.raises(ValueError, match="permutation"):
        Game(board, [PassiveAgent(f"P{i}") for i in range(4)], seed=0, turn_order=[0, 0, 1, 2])


def test_game_meta_logged_with_lineup(board):
    plan = build_schedule(POOL, 1, run_seed=5)[0]
    agents = [LLMAgent(plan.ordered_models[i], MockProvider(i), seat=i) for i in range(4)]
    meta = {"game_index": plan.game_index, "lineup": list(plan.ordered_models)}
    game = Game(board, agents, seed=plan.game_seed, turn_order=[0, 1, 2, 3], metadata=meta)
    game.run()
    metas = [e for e in game.state.event_log if e.type is EventType.GAME_META]
    assert len(metas) == 1
    assert metas[0].data["lineup"] == list(plan.ordered_models)


def test_non_tournament_game_emits_no_game_meta(board):
    # No metadata -> the GAME_META event must be absent (inert for bot/Step-2 games).
    game = Game(board, [PassiveAgent(f"P{i}") for i in range(4)], seed=1)
    game.run()
    assert not any(e.type is EventType.GAME_META for e in game.state.event_log)
