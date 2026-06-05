"""Jail: three-doubles, doubles-exit, paying, and the forced third-turn pay."""

from __future__ import annotations

from snake_eyes.engine.actions import PayJailFine
from snake_eyes.engine.phases import TurnPhase

from tests.conftest import PassiveAgent, force_dice, new_game


class PayJailAgent(PassiveAgent):
    def choose_action(self, view):
        if view.phase is TurnPhase.JAIL_DECISION:
            return PayJailFine(player_id=view.actor_id)
        return super().choose_action(view)


def test_three_doubles_sends_to_jail_without_moving(board):
    g = new_game(board)
    g.state.players[0].position = 0
    force_dice(g, [(3, 3), (5, 5), (1, 1)])  # benign landings, then 3rd double
    g.play_turn()
    assert g.state.players[0].in_jail is True
    assert g.state.players[0].position == 10
    # The third double did not resolve its destination (would have been 18).


def test_doubles_exit_moves_without_reroll(board):
    g = new_game(board)
    g.state.players[0].in_jail = True
    g.state.players[0].position = 10
    force_dice(g, [(2, 2), (6, 6)])  # doubles to leave; second roll must NOT be used
    g.play_turn()
    assert g.state.players[0].in_jail is False
    assert g.state.players[0].position == 14  # moved 4 only, no re-roll


def test_pay_to_leave_jail_feeds_pot(board):
    g = new_game(board, agent_cls=PayJailAgent)
    g.state.players[0].in_jail = True
    g.state.players[0].position = 10
    g.state.players[0].cash = 500
    force_dice(g, [(1, 2)])  # post-pay move of 3
    g.play_turn()
    assert g.state.players[0].in_jail is False
    assert g.state.players[0].cash == 450
    assert g.state.pot.amount == 50
    assert g.state.players[0].position == 13


def test_failed_roll_stays_in_jail(board):
    g = new_game(board)
    g.state.players[0].in_jail = True
    g.state.players[0].jail_turns = 0
    g.state.players[0].position = 10
    force_dice(g, [(1, 2)])
    g.play_turn()
    assert g.state.players[0].in_jail is True
    assert g.state.players[0].jail_turns == 1
    assert g.state.players[0].position == 10


def test_forced_pay_after_third_turn(board):
    g = new_game(board)
    g.state.players[0].in_jail = True
    g.state.players[0].jail_turns = 2  # third attempt this turn
    g.state.players[0].position = 10
    g.state.players[0].cash = 500
    force_dice(g, [(1, 2)])  # fails doubles -> forced pay, then move 3
    g.play_turn()
    assert g.state.players[0].in_jail is False
    assert g.state.players[0].cash == 450
    assert g.state.pot.amount == 50
    assert g.state.players[0].position == 13
