"""Both bankruptcy paths and last-player-standing."""

from __future__ import annotations

from snake_eyes.engine.rules import bankruptcy

from tests.conftest import new_game, own

MED, BALTIC = 1, 3


def test_bankrupt_to_bank_returns_properties_unowned(board):
    g = new_game(board)
    own(g.state, 0, MED, BALTIC)
    g.state.properties[MED].houses = 2
    g.state.players[0].cash = 50
    g.state.players[0].goojf_chance = 1
    houses0 = g.state.bank.houses_remaining
    gid = g.state.chance.goojf_card_id

    bankruptcy.bankrupt_to_bank(g.state, 0)

    assert g.state.players[0].bankrupt is True
    assert g.state.players[0].cash == 0
    assert g.state.owner_of(MED) is None
    assert g.state.owner_of(BALTIC) is None
    assert g.state.properties[MED].houses == 0
    assert g.state.bank.houses_remaining == houses0 + 2  # supply restored
    assert g.state.chance.order[-1] == gid  # GOOJF returned to deck


def test_bankrupt_to_player_transfers_estate(board):
    g = new_game(board)
    own(g.state, 0, MED, BALTIC)
    g.state.properties[MED].mortgaged = True
    g.state.properties[BALTIC].houses = 1
    g.state.players[0].cash = 30
    g.state.players[1].cash = 500
    houses0 = g.state.bank.houses_remaining

    bankruptcy.bankrupt_to_player(g.state, 0, 1)

    assert g.state.players[0].bankrupt is True
    assert g.state.owner_of(MED) == 1
    assert g.state.owner_of(BALTIC) == 1
    assert g.state.properties[MED].mortgaged is True  # stays mortgaged
    assert g.state.properties[BALTIC].houses == 0  # building sold to bank
    assert g.state.bank.houses_remaining == houses0 + 1
    # creditor: +30 cash +25 house refund -3 mortgage interest (10% of 30) = +52
    assert g.state.players[1].cash == 552


def test_last_player_standing_wins(board):
    g = new_game(board)
    for pid in (0, 2, 3):
        g.state.players[pid].bankrupt = True
    g._check_game_over()
    assert g.state.finished is True
    assert g.state.winner_id == 1
