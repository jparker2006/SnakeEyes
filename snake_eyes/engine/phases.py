"""Turn phases and the legal action set per phase.

The phase a game is in determines which structured actions an agent may submit.
The validator (:mod:`snake_eyes.engine.validation`) uses these sets as the first
gate before checking action-specific legality against true state.
"""

from __future__ import annotations

from enum import StrEnum


class TurnPhase(StrEnum):
    # Agent-facing decision phases (the engine pauses here for an action):
    JAIL_DECISION = "jail_decision"  # in jail: pay / use card / roll for doubles
    PRE_ROLL = "pre_roll"  # manage estate, then roll
    BUY_DECISION = "buy_decision"  # landed on an unowned ownable square
    TRADE_RESPONSE = "trade_response"  # counterparty must accept/reject a proposal
    POST_ROLL = "post_roll"  # manage estate, then end turn (or re-roll on doubles)
    RESOLVE_DEBT = "resolve_debt"  # cash < 0: liquidate or declare bankruptcy
    GAME_OVER = "game_over"


# Action type names legal in each agent-facing phase. The validator additionally
# enforces action-specific legality (ownership, cash, even-build, etc.).
LEGAL_ACTIONS: dict[TurnPhase, frozenset[str]] = {
    TurnPhase.JAIL_DECISION: frozenset({"PayJailFine", "UseGetOutOfJailFree", "RollForJail"}),
    TurnPhase.PRE_ROLL: frozenset(
        {
            "BuildHouse",
            "SellHouse",
            "MortgageProperty",
            "UnmortgageProperty",
            "ProposeTrade",
            "RollDice",
        }
    ),
    TurnPhase.BUY_DECISION: frozenset({"BuyProperty", "DeclineProperty"}),
    # ProposeTrade here is a *counter-offer* back to the proposer (Step 2 negotiation).
    TurnPhase.TRADE_RESPONSE: frozenset({"AcceptTrade", "RejectTrade", "ProposeTrade"}),
    TurnPhase.POST_ROLL: frozenset(
        {
            "BuildHouse",
            "SellHouse",
            "MortgageProperty",
            "UnmortgageProperty",
            "ProposeTrade",
            "EndTurn",
        }
    ),
    TurnPhase.RESOLVE_DEBT: frozenset({"SellHouse", "MortgageProperty", "DeclareBankruptcy"}),
    TurnPhase.GAME_OVER: frozenset(),
}
