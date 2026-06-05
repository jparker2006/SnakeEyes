"""The single referee gate. Every action passes through ``validate`` before any
state mutation. Rejections carry a machine code plus a human-readable reason so
the agent can be re-solicited; resolvers downstream assume validated input.
"""

from __future__ import annotations

from snake_eyes.engine.actions import (
    AcceptTrade,
    Action,
    BuildHouse,
    BuyProperty,
    DeclareBankruptcy,
    DeclineProperty,
    MortgageProperty,
    PayJailFine,
    ProposeTrade,
    RejectTrade,
    RollForJail,
    SellHouse,
    UnmortgageProperty,
    UseGetOutOfJailFree,
)
from snake_eyes.engine.phases import LEGAL_ACTIONS, TurnPhase
from snake_eyes.engine.reject import Ok, Reject, RejectCode, ValidationResult
from snake_eyes.engine.rules import building
from snake_eyes.engine.rules.mortgage import unmortgage_cost
from snake_eyes.engine.rules.trade import validate_trade
from snake_eyes.engine.state import GameState


def _reject(code: RejectCode, message: str) -> Reject:
    return Reject(code=code, message=message)


def validate(state: GameState, action: Action, actor_id: int) -> ValidationResult:
    """Validate ``action`` from ``actor_id`` against the current state and phase."""
    # 1. Right actor.
    if action.player_id != actor_id:
        return _reject(
            RejectCode.NOT_YOUR_TURN,
            f"player {action.player_id} cannot act; expected player {actor_id}",
        )
    # 2. Action legal in the current phase.
    legal = LEGAL_ACTIONS.get(state.phase, frozenset())
    if action.type_name not in legal:
        return _reject(
            RejectCode.WRONG_PHASE,
            f"{action.type_name} is not legal in phase {state.phase}",
        )
    # 3. Action-specific legality.
    handler = _HANDLERS.get(type(action))
    if handler is None:
        return Ok()
    return handler(state, action, actor_id)


# --- per-action handlers -------------------------------------------------------


def _v_buy(state: GameState, action: BuyProperty, actor_id: int) -> ValidationResult:
    if action.index != state.pending_buy_index:
        return _reject(RejectCode.WRONG_PROPERTY, f"square {action.index} is not on offer")
    ps = state.properties.get(action.index)
    if ps is None:
        return _reject(RejectCode.NOT_OWNABLE, f"square {action.index} is not ownable")
    if ps.owner_id is not None:
        return _reject(RejectCode.ALREADY_OWNED, f"square {action.index} is already owned")
    price = state.board.square(action.index).price
    assert price is not None
    if state.players[actor_id].cash < price:
        return _reject(RejectCode.INSUFFICIENT_CASH, f"need ${price} to buy")
    return Ok()


def _v_decline(state: GameState, action: DeclineProperty, actor_id: int) -> ValidationResult:
    if action.index != state.pending_buy_index:
        return _reject(RejectCode.WRONG_PROPERTY, f"square {action.index} is not on offer")
    return Ok()


def _v_build(state: GameState, action: BuildHouse, actor_id: int) -> ValidationResult:
    code = building.build_legality(state, actor_id, action.index)
    if code is not None:
        return _reject(code, f"cannot build on square {action.index}: {code}")
    house_cost = state.board.square(action.index).house_cost
    assert house_cost is not None
    if state.players[actor_id].cash < house_cost:
        return _reject(RejectCode.INSUFFICIENT_CASH, f"need ${house_cost} to build")
    return Ok()


def _v_sell(state: GameState, action: SellHouse, actor_id: int) -> ValidationResult:
    forced = state.phase is TurnPhase.RESOLVE_DEBT
    code = building.sell_legality(state, actor_id, action.index, forced)
    if code is not None:
        return _reject(code, f"cannot sell on square {action.index}: {code}")
    return Ok()


def _v_mortgage(state: GameState, action: MortgageProperty, actor_id: int) -> ValidationResult:
    ps = state.properties.get(action.index)
    if ps is None:
        return _reject(RejectCode.NOT_OWNABLE, f"square {action.index} is not ownable")
    if ps.owner_id != actor_id:
        return _reject(RejectCode.NOT_OWNER, f"you do not own square {action.index}")
    if ps.mortgaged:
        return _reject(RejectCode.ALREADY_MORTGAGED, f"square {action.index} is already mortgaged")
    # Must sell all buildings in the colour group before mortgaging any member.
    group = state.board.group_for(action.index)
    if any(state.properties[i].is_developed for i in group):
        return _reject(
            RejectCode.HAS_BUILDINGS_CANT_MORTGAGE,
            "sell all buildings in the colour group before mortgaging",
        )
    return Ok()


def _v_unmortgage(state: GameState, action: UnmortgageProperty, actor_id: int) -> ValidationResult:
    ps = state.properties.get(action.index)
    if ps is None:
        return _reject(RejectCode.NOT_OWNABLE, f"square {action.index} is not ownable")
    if ps.owner_id != actor_id:
        return _reject(RejectCode.NOT_OWNER, f"you do not own square {action.index}")
    if not ps.mortgaged:
        return _reject(RejectCode.NOT_MORTGAGED, f"square {action.index} is not mortgaged")
    mortgage = state.board.square(action.index).mortgage
    assert mortgage is not None
    cost = unmortgage_cost(mortgage)
    if state.players[actor_id].cash < cost:
        return _reject(RejectCode.INSUFFICIENT_CASH, f"need ${cost} to lift the mortgage")
    return Ok()


def _v_pay_jail(state: GameState, action: PayJailFine, actor_id: int) -> ValidationResult:
    p = state.players[actor_id]
    if not p.in_jail:
        return _reject(RejectCode.NOT_IN_JAIL, "you are not in jail")
    if p.cash < state.board.meta.jail_fine:
        return _reject(RejectCode.INSUFFICIENT_CASH, "not enough cash to pay the jail fine")
    return Ok()


def _v_goojf(state: GameState, action: UseGetOutOfJailFree, actor_id: int) -> ValidationResult:
    p = state.players[actor_id]
    if not p.in_jail:
        return _reject(RejectCode.NOT_IN_JAIL, "you are not in jail")
    if p.total_goojf < 1:
        return _reject(RejectCode.NO_GOOJF_CARD, "you have no Get Out of Jail Free card")
    return Ok()


def _v_roll_jail(state: GameState, action: RollForJail, actor_id: int) -> ValidationResult:
    if not state.players[actor_id].in_jail:
        return _reject(RejectCode.NOT_IN_JAIL, "you are not in jail")
    return Ok()


def _v_propose_trade(state: GameState, action: ProposeTrade, actor_id: int) -> ValidationResult:
    if not (0 <= action.to_player < len(state.players)):
        return _reject(RejectCode.MALFORMED, f"no such player {action.to_player}")
    code = validate_trade(state, actor_id, action.to_player, action.give, action.receive)
    if code is not None:
        return _reject(code, f"illegal trade: {code}")
    return Ok()


def _v_trade_response(
    state: GameState, action: AcceptTrade | RejectTrade, actor_id: int
) -> ValidationResult:
    if state.pending_trade is None or state.pending_trade.target_id != actor_id:
        return _reject(RejectCode.MALFORMED, "no pending trade addressed to you")
    return Ok()


def _v_bankruptcy(state: GameState, action: DeclareBankruptcy, actor_id: int) -> ValidationResult:
    return Ok()


_HANDLERS = {
    BuyProperty: _v_buy,
    DeclineProperty: _v_decline,
    BuildHouse: _v_build,
    SellHouse: _v_sell,
    MortgageProperty: _v_mortgage,
    UnmortgageProperty: _v_unmortgage,
    PayJailFine: _v_pay_jail,
    UseGetOutOfJailFree: _v_goojf,
    RollForJail: _v_roll_jail,
    ProposeTrade: _v_propose_trade,
    AcceptTrade: _v_trade_response,
    RejectTrade: _v_trade_response,
    DeclareBankruptcy: _v_bankruptcy,
}
