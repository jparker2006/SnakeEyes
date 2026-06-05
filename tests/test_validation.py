"""The referee: rejections with reasons, and the retry -> safe-fallback contract."""

from __future__ import annotations

from snake_eyes.engine.actions import BuildHouse, EndTurn, RollDice
from snake_eyes.engine.events import EventType
from snake_eyes.engine.phases import TurnPhase
from snake_eyes.engine.reject import Ok, Reject, RejectCode
from snake_eyes.engine.validation import validate

from tests.conftest import PassiveAgent, new_game, own


def test_action_out_of_turn_rejected(board):
    g = new_game(board)
    g.state.phase = TurnPhase.PRE_ROLL
    result = validate(g.state, RollDice(player_id=1), actor_id=0)
    assert isinstance(result, Reject)
    assert result.code is RejectCode.NOT_YOUR_TURN


def test_wrong_phase_rejected(board):
    g = new_game(board)
    g.state.phase = TurnPhase.PRE_ROLL
    result = validate(g.state, EndTurn(player_id=0), actor_id=0)
    assert isinstance(result, Reject)
    assert result.code is RejectCode.WRONG_PHASE


def test_reject_carries_reason_message(board):
    g = new_game(board)
    g.state.phase = TurnPhase.PRE_ROLL
    own(g.state, 0, 1)  # one brown only, no monopoly
    g.state.players[0].cash = 1000
    result = validate(g.state, BuildHouse(player_id=0, index=1), actor_id=0)
    assert isinstance(result, Reject)
    assert result.code is RejectCode.NO_MONOPOLY
    assert result.message


def test_legal_action_accepted(board):
    g = new_game(board)
    g.state.phase = TurnPhase.PRE_ROLL
    assert isinstance(validate(g.state, RollDice(player_id=0), actor_id=0), Ok)


class AlwaysIllegalAgent(PassiveAgent):
    """Always submits a wrong-phase action to exercise reject/retry/fallback."""

    def choose_action(self, view):
        return EndTurn(player_id=view.actor_id)  # illegal during BUY_DECISION


def test_retry_then_fallback_to_safe_default(board):
    g = new_game(board, agent_cls=AlwaysIllegalAgent)
    g.state.players[0].cash = 1000
    g.offer_buy(0, 6)  # Oriental Avenue, unowned
    # After retry_cap rejections the engine forces the safe default: decline.
    assert g.state.owner_of(6) is None
    assert g.state.players[0].illegal_attempts == g.retry_cap
    assert g.state.players[0].total_attempts == g.retry_cap
    assert g.state.players[0].illegal_rate == 1.0
    assert any(e.type is EventType.FALLBACK_APPLIED for e in g.state.event_log)


def test_illegal_rate_zero_for_clean_play(board):
    g = new_game(board, agent_cls=PassiveAgent)
    g.state.players[0].cash = 1000
    g.offer_buy(0, 6)
    assert g.state.players[0].illegal_attempts == 0
    assert g.state.owner_of(6) is None  # passive declines
