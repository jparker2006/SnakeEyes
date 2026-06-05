"""The max-rounds backstop and net-worth ranking."""

from __future__ import annotations

from tests.conftest import new_game


def test_backstop_ranks_by_net_worth(board):
    g = new_game(board)
    cash = {0: 100, 1: 400, 2: 200, 3: 300}
    for pid, c in cash.items():
        g.state.players[pid].cash = c
    g.state.round_number = board.house_rules.max_rounds_backstop + 1

    result = g.run()  # immediately backstops

    assert result.backstopped is True
    assert result.ranking == [1, 3, 2, 0]  # by net worth (cash only here)
    assert result.winner_id == 1


def test_net_worth_includes_property_and_buildings(board):
    from snake_eyes.engine.rules.networth import net_worth

    from tests.conftest import own

    g = new_game(board)
    g.state.players[0].cash = 100
    own(g.state, 0, 1)  # Mediterranean, price 60
    g.state.properties[1].houses = 2  # 2 * 50
    assert net_worth(g.state, 0) == 100 + 60 + 100


def test_net_worth_uses_mortgage_value_when_mortgaged(board):
    from snake_eyes.engine.rules.networth import net_worth

    from tests.conftest import own

    g = new_game(board)
    g.state.players[0].cash = 0
    own(g.state, 0, 1)  # Mediterranean, mortgage 30
    g.state.properties[1].mortgaged = True
    assert net_worth(g.state, 0) == 30
