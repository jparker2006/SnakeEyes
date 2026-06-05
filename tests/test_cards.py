"""Card effects (all 10 types) and the Get-Out-of-Jail-Free lifecycle."""

from __future__ import annotations

from snake_eyes.engine.rules import cards

from tests.conftest import BuyerAgent, force_dice, new_game, own


def card(board, card_id):
    for c in (*board.chance, *board.community_chest):
        if c.id == card_id:
            return c
    raise KeyError(card_id)


def test_collect_card(board):
    g = new_game(board)
    g.state.players[0].cash = 100
    cards.resolve_card_effect(g, 0, card(board, "ch08"))  # collect $50
    assert g.state.players[0].cash == 150


def test_pay_fine_feeds_pot(board):
    g = new_game(board)
    g.state.players[0].cash = 100
    cards.resolve_card_effect(g, 0, card(board, "ch13"))  # speeding $15
    assert g.state.players[0].cash == 85
    assert g.state.pot.amount == 15


def test_advance_to_go_collects_salary(board):
    g = new_game(board)
    g.state.players[0].position = 7
    g.state.players[0].cash = 0
    cards.resolve_card_effect(g, 0, card(board, "ch02"))  # advance to Go
    assert g.state.players[0].position == 0
    assert g.state.players[0].cash == 200


def test_advance_forward_without_passing_go(board):
    g = new_game(board, agent_cls=BuyerAgent)
    g.state.players[0].position = 7
    g.state.players[0].cash = 1000
    cards.resolve_card_effect(g, 0, card(board, "ch01"))  # advance to Boardwalk (39)
    assert g.state.players[0].position == 39
    # Bought Boardwalk (400), no Go salary.
    assert g.state.players[0].cash == 600


def test_advance_passing_go_collects(board):
    g = new_game(board, agent_cls=BuyerAgent)
    g.state.players[0].position = 36
    g.state.players[0].cash = 0
    cards.resolve_card_effect(g, 0, card(board, "ch14"))  # to Reading RR (5), passes Go
    assert g.state.players[0].position == 5
    # +200 salary, then buys Reading (200) -> back to 0.
    assert g.state.players[0].cash == 0


def test_go_back_three_onto_tax_feeds_pot(board):
    g = new_game(board)
    g.state.players[0].position = 7  # Chance -> back 3 -> Income Tax (4)
    g.state.players[0].cash = 500
    cards.resolve_card_effect(g, 0, card(board, "ch10"))
    assert g.state.players[0].position == 4
    assert g.state.players[0].cash == 300  # paid $200 income tax
    assert g.state.pot.amount == 200


def test_pay_each_is_player_to_player(board):
    g = new_game(board)
    for p in g.state.players:
        p.cash = 500
    cards.resolve_card_effect(g, 0, card(board, "ch15"))  # chairman: pay each $50
    assert g.state.players[0].cash == 500 - 150
    assert all(g.state.players[i].cash == 550 for i in (1, 2, 3))
    assert g.state.pot.amount == 0


def test_collect_from_each(board):
    g = new_game(board)
    for p in g.state.players:
        p.cash = 500
    cards.resolve_card_effect(g, 0, card(board, "cc09"))  # birthday: collect $10 each
    assert g.state.players[0].cash == 530
    assert all(g.state.players[i].cash == 490 for i in (1, 2, 3))


def test_go_to_jail_card(board):
    g = new_game(board)
    g.state.players[0].position = 22
    cards.resolve_card_effect(g, 0, card(board, "cc06"))
    assert g.state.players[0].in_jail is True
    assert g.state.players[0].position == 10


def test_repairs_cost_to_pot(board):
    g = new_game(board)
    own(g.state, 0, 1, 3)
    g.state.properties[1].houses = 3
    g.state.properties[3].has_hotel = True
    g.state.players[0].cash = 1000
    cards.resolve_card_effect(g, 0, card(board, "cc14"))  # 40/house, 115/hotel
    cost = 3 * 40 + 1 * 115
    assert g.state.players[0].cash == 1000 - cost
    assert g.state.pot.amount == cost


def test_nearest_railroad_pays_double(board):
    g = new_game(board)
    own(g.state, 1, 15)  # player 1 owns Pennsylvania RR
    g.state.players[0].position = 7
    g.state.players[0].cash = 500
    cards.resolve_card_effect(g, 0, card(board, "ch05"))  # nearest RR, pay 2x
    assert g.state.players[0].position == 15
    assert g.state.players[0].cash == 500 - 50  # 2 * 25
    assert g.state.players[1].cash == g.state.board.meta.starting_cash + 50


def test_nearest_utility_pays_ten_times_fresh_dice(board):
    g = new_game(board)
    own(g.state, 1, 12)  # player 1 owns Electric Company
    g.state.players[0].position = 7
    g.state.players[0].cash = 500
    force_dice(g, [(3, 4)])  # fresh roll of 7
    cards.resolve_card_effect(g, 0, card(board, "ch07"))  # nearest utility, 10x dice
    assert g.state.players[0].position == 12
    assert g.state.players[0].cash == 500 - 70


def test_nearest_railroad_unowned_offers_buy(board):
    g = new_game(board)  # PassiveAgent declines
    g.state.players[0].position = 7
    g.state.players[0].cash = 500
    cards.resolve_card_effect(g, 0, card(board, "ch05"))
    assert g.state.players[0].position == 15
    assert g.state.owner_of(15) is None  # declined; stays in bank
    assert g.state.players[0].cash == 500


def test_goojf_leaves_deck_on_draw_and_returns_on_use(board):
    g = new_game(board)
    deck = g.state.chance
    gid = deck.goojf_card_id
    deck.order.remove(gid)
    deck.order.appendleft(gid)  # force it to the top
    g._draw_and_resolve_card(0, "chance")
    assert g.state.players[0].goojf_chance == 1
    assert gid not in deck.order  # left the deck while held
    # Use it to leave jail: it returns to the bottom.
    g.state.players[0].in_jail = True
    g._use_goojf(0)
    assert g.state.players[0].goojf_chance == 0
    assert deck.order[-1] == gid


def test_non_goojf_card_returns_to_bottom(board):
    g = new_game(board)
    deck = g.state.community_chest
    top = "cc15"  # beauty contest: collect $10 (benign)
    deck.order.remove(top)
    deck.order.appendleft(top)
    g._draw_and_resolve_card(0, "community_chest")
    assert deck.order[-1] == top
