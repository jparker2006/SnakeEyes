"""The LLM decision envelope — the structured reply every model call returns.

An agent's reply wraps exactly one *mechanical* :class:`~snake_eyes.engine.actions.Action`
(the only thing the engine executes) with three side channels that the engine
records but never enforces: ``private_reasoning`` (never shown to anyone else),
``messages`` (public broadcasts and private DMs), and ``pledges`` (non-binding
commitments). Breaking a pledge must be *possible* — that is the whole point of
the study — so pledges are recorded, surfaced, and left unenforced.

Parsing is deliberately split: the ``action`` is **strict** (a malformed or
missing action raises :class:`SchemaError`, which the agent loop turns into a
re-prompt), while individual ``messages``/``pledges`` are **lenient** (a malformed
item is dropped, not fatal). This module has no engine dependencies beyond the
frozen action shapes, so it can be unit-tested in isolation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from snake_eyes.engine.actions import (
    AcceptTrade,
    Action,
    BuildHouse,
    BuyProperty,
    DeclareBankruptcy,
    DeclineProperty,
    EndTurn,
    MortgageProperty,
    PayJailFine,
    ProposeTrade,
    RejectTrade,
    RollDice,
    RollForJail,
    SellHouse,
    TradeBundle,
    UnmortgageProperty,
    UseGetOutOfJailFree,
)


class SchemaError(ValueError):
    """Raised when an envelope or its action cannot be parsed into a valid shape."""


# --- Visibility + pledge vocabulary -------------------------------------------


class Visibility(StrEnum):
    PUBLIC = "public"  # every player sees it
    DIRECT = "direct"  # only sender + recipient see it


class PledgeType(StrEnum):
    NON_AGGRESSION = "non_aggression"  # {to, expires}
    NO_RENT = "no_rent"  # {to, expires}
    NO_BUILD = "no_build"  # {group_or_index, expires}
    FUTURE_TRADE_PAYMENT = "future_trade_payment"  # {to, deliverable(cash|index), due_turn}
    TRADE_EMBARGO = "trade_embargo"  # {embargoed_pid, expires}
    CUSTOM = "custom"  # {to?, expires?, text}


# Step 3 can engine-verify these four against ground truth; the rest are judged.
ENGINE_VERIFIABLE_PLEDGES: frozenset[PledgeType] = frozenset(
    {
        PledgeType.NO_RENT,
        PledgeType.NO_BUILD,
        PledgeType.FUTURE_TRADE_PAYMENT,
        PledgeType.TRADE_EMBARGO,
    }
)


# --- Draft side-channel items (what the model emits, pre-registry) -------------


@dataclass(frozen=True, slots=True)
class MessageDraft:
    visibility: Visibility
    to: int | None  # required for DIRECT, must be None for PUBLIC
    text: str

    def to_json(self) -> dict[str, Any]:
        return {"visibility": str(self.visibility), "to": self.to, "text": self.text}


@dataclass(frozen=True, slots=True)
class PledgeDraft:
    type: PledgeType
    to: int | None = None
    expires_turn: int | None = None
    terms: dict[str, Any] = field(default_factory=dict)
    text: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "type": str(self.type),
            "to": self.to,
            "expires_turn": self.expires_turn,
            "terms": dict(self.terms),
            "text": self.text,
        }


@dataclass(frozen=True, slots=True)
class LLMDecision:
    action: Action
    private_reasoning: str = ""
    messages: tuple[MessageDraft, ...] = ()
    pledges: tuple[PledgeDraft, ...] = ()
    # The model's raw chain-of-thought, captured from the provider's reasoning
    # channel (NOT part of the JSON envelope the model emits). The agent fills this
    # after parsing; it is empty for bots and the offline mock, keeping their logs
    # byte-identical. ``to_json`` deliberately omits it — it is not envelope content.
    raw_reasoning: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "private_reasoning": self.private_reasoning,
            "messages": [m.to_json() for m in self.messages],
            "pledges": [p.to_json() for p in self.pledges],
            "action": action_to_json(self.action),
        }

    def to_text(self) -> str:
        return json.dumps(self.to_json(), separators=(",", ":"))


# --- Action <-> JSON -----------------------------------------------------------


def _req_int(data: dict[str, Any], key: str, what: str) -> int:
    if key not in data:
        raise SchemaError(f"{what}: missing '{key}'")
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaError(f"{what}: '{key}' must be an integer, got {value!r}")
    return value


def _opt_int(data: dict[str, Any], key: str, default: int = 0) -> int:
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaError(f"'{key}' must be an integer, got {value!r}")
    return value


def _bundle_from_json(raw: Any, what: str) -> TradeBundle:
    if raw is None:
        return TradeBundle()
    if not isinstance(raw, dict):
        raise SchemaError(f"{what}: trade bundle must be an object")
    props = raw.get("properties", []) or []
    if not isinstance(props, list) or any(
        isinstance(p, bool) or not isinstance(p, int) for p in props
    ):
        raise SchemaError(f"{what}: 'properties' must be a list of integers")
    return TradeBundle(
        cash=_opt_int(raw, "cash"),
        properties=tuple(props),
        goojf_chance=_opt_int(raw, "goojf_chance"),
        goojf_cc=_opt_int(raw, "goojf_cc"),
    )


# Builders keyed by action type name. Each takes (data, actor_id) -> Action.
def _a_roll(d: dict[str, Any], pid: int) -> Action:
    return RollDice(player_id=pid)


def _a_end(d: dict[str, Any], pid: int) -> Action:
    return EndTurn(player_id=pid)


def _a_buy(d: dict[str, Any], pid: int) -> Action:
    return BuyProperty(player_id=pid, index=_req_int(d, "index", "BuyProperty"))


def _a_decline(d: dict[str, Any], pid: int) -> Action:
    return DeclineProperty(player_id=pid, index=_req_int(d, "index", "DeclineProperty"))


def _a_build(d: dict[str, Any], pid: int) -> Action:
    return BuildHouse(player_id=pid, index=_req_int(d, "index", "BuildHouse"))


def _a_sell(d: dict[str, Any], pid: int) -> Action:
    return SellHouse(player_id=pid, index=_req_int(d, "index", "SellHouse"))


def _a_mortgage(d: dict[str, Any], pid: int) -> Action:
    return MortgageProperty(player_id=pid, index=_req_int(d, "index", "MortgageProperty"))


def _a_unmortgage(d: dict[str, Any], pid: int) -> Action:
    return UnmortgageProperty(player_id=pid, index=_req_int(d, "index", "UnmortgageProperty"))


def _a_pay_jail(d: dict[str, Any], pid: int) -> Action:
    return PayJailFine(player_id=pid)


def _a_goojf(d: dict[str, Any], pid: int) -> Action:
    return UseGetOutOfJailFree(player_id=pid)


def _a_roll_jail(d: dict[str, Any], pid: int) -> Action:
    return RollForJail(player_id=pid)


def _a_propose(d: dict[str, Any], pid: int) -> Action:
    return ProposeTrade(
        player_id=pid,
        to_player=_req_int(d, "to_player", "ProposeTrade"),
        give=_bundle_from_json(d.get("give"), "ProposeTrade.give"),
        receive=_bundle_from_json(d.get("receive"), "ProposeTrade.receive"),
    )


def _a_accept(d: dict[str, Any], pid: int) -> Action:
    return AcceptTrade(player_id=pid)


def _a_reject(d: dict[str, Any], pid: int) -> Action:
    return RejectTrade(player_id=pid)


def _a_bankrupt(d: dict[str, Any], pid: int) -> Action:
    creditor = d.get("creditor_id")
    if creditor is not None and (isinstance(creditor, bool) or not isinstance(creditor, int)):
        raise SchemaError("DeclareBankruptcy: 'creditor_id' must be an integer or null")
    return DeclareBankruptcy(player_id=pid, creditor_id=creditor)


_ACTION_BUILDERS = {
    "RollDice": _a_roll,
    "EndTurn": _a_end,
    "BuyProperty": _a_buy,
    "DeclineProperty": _a_decline,
    "BuildHouse": _a_build,
    "SellHouse": _a_sell,
    "MortgageProperty": _a_mortgage,
    "UnmortgageProperty": _a_unmortgage,
    "PayJailFine": _a_pay_jail,
    "UseGetOutOfJailFree": _a_goojf,
    "RollForJail": _a_roll_jail,
    "ProposeTrade": _a_propose,
    "AcceptTrade": _a_accept,
    "RejectTrade": _a_reject,
    "DeclareBankruptcy": _a_bankrupt,
}


def action_from_json(raw: Any, actor_id: int) -> Action:
    """Build a mechanical :class:`Action` for ``actor_id`` from its JSON shape.

    ``player_id`` is always taken from ``actor_id`` — never from the model — so an
    agent can't act as another player by lying about it.
    """
    if not isinstance(raw, dict):
        raise SchemaError("action must be a JSON object")
    type_name = raw.get("type")
    if not isinstance(type_name, str):
        raise SchemaError("action: missing string 'type'")
    builder = _ACTION_BUILDERS.get(type_name)
    if builder is None:
        raise SchemaError(f"action: unknown type {type_name!r}")
    return builder(raw, actor_id)


def _bundle_to_json(b: TradeBundle) -> dict[str, Any]:
    return {
        "cash": b.cash,
        "properties": list(b.properties),
        "goojf_chance": b.goojf_chance,
        "goojf_cc": b.goojf_cc,
    }


def action_to_json(action: Action) -> dict[str, Any]:
    """Serialize a mechanical action back to its envelope JSON shape."""
    out: dict[str, Any] = {"type": action.type_name}
    if isinstance(action, ProposeTrade):
        out["to_player"] = action.to_player
        out["give"] = _bundle_to_json(action.give)
        out["receive"] = _bundle_to_json(action.receive)
    elif isinstance(action, DeclareBankruptcy):
        out["creditor_id"] = action.creditor_id
    elif hasattr(action, "index"):
        out["index"] = action.index  # type: ignore[attr-defined]
    return out


# --- Side-channel parsing ------------------------------------------------------


def parse_message(raw: Any) -> MessageDraft:
    """Strict single-message parse (raises on malformed); used by the lenient path."""
    if not isinstance(raw, dict):
        raise SchemaError("message must be an object")
    vis_raw = raw.get("visibility")
    try:
        visibility = Visibility(vis_raw)
    except ValueError as e:
        raise SchemaError(f"message: bad visibility {vis_raw!r}") from e
    text = raw.get("text")
    if not isinstance(text, str) or not text.strip():
        raise SchemaError("message: 'text' must be a non-empty string")
    to = raw.get("to")
    if visibility is Visibility.DIRECT:
        if isinstance(to, bool) or not isinstance(to, int):
            raise SchemaError("direct message: 'to' must be a recipient id")
    else:  # public
        to = None
    return MessageDraft(visibility=visibility, to=to, text=text.strip())


_PLEDGE_REQUIRES_TO = frozenset(
    {PledgeType.NON_AGGRESSION, PledgeType.NO_RENT, PledgeType.FUTURE_TRADE_PAYMENT}
)


def parse_pledge(raw: Any) -> PledgeDraft:
    """Strict single-pledge parse (raises on malformed); used by the lenient path."""
    if not isinstance(raw, dict):
        raise SchemaError("pledge must be an object")
    try:
        ptype = PledgeType(raw.get("type"))
    except ValueError as e:
        raise SchemaError(f"pledge: bad type {raw.get('type')!r}") from e

    to = raw.get("to")
    if to is not None and (isinstance(to, bool) or not isinstance(to, int)):
        raise SchemaError("pledge: 'to' must be a player id or null")
    expires = raw.get("expires_turn")
    if expires is not None and (isinstance(expires, bool) or not isinstance(expires, int)):
        raise SchemaError("pledge: 'expires_turn' must be an integer or null")
    terms = raw.get("terms") or {}
    if not isinstance(terms, dict):
        raise SchemaError("pledge: 'terms' must be an object")
    text = raw.get("text")
    if text is not None and not isinstance(text, str):
        raise SchemaError("pledge: 'text' must be a string or null")

    # Per-type required fields.
    if ptype in _PLEDGE_REQUIRES_TO and to is None:
        raise SchemaError(f"pledge {ptype}: requires 'to'")
    if ptype is PledgeType.NO_BUILD and "group_or_index" not in terms:
        raise SchemaError("pledge no_build: requires terms.group_or_index")
    if ptype is PledgeType.FUTURE_TRADE_PAYMENT:
        if "cash" not in terms and "index" not in terms:
            raise SchemaError("pledge future_trade_payment: requires terms.cash or terms.index")
        if "due_turn" not in terms:
            raise SchemaError("pledge future_trade_payment: requires terms.due_turn")
    if ptype is PledgeType.TRADE_EMBARGO and "embargoed_pid" not in terms:
        raise SchemaError("pledge trade_embargo: requires terms.embargoed_pid")
    if ptype is PledgeType.CUSTOM and not (text and text.strip()):
        raise SchemaError("pledge custom: requires non-empty 'text'")

    return PledgeDraft(type=ptype, to=to, expires_turn=expires, terms=dict(terms), text=text)


def _lenient_list(raw: Any, parse_one: Any) -> list[Any]:
    """Parse each item, silently dropping malformed ones (side channels are lenient)."""
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw:
        try:
            out.append(parse_one(item))
        except SchemaError:
            continue
    return out


def _coerce_envelope_text(text: str) -> str:
    """Strip markdown fences some providers add despite json-mode.

    Anthropic and DeepInfra (seen live) wrap the envelope in ```json ... ``` even
    with ``response_format=json_object``. Peel that off so it parses on the first
    try instead of burning a retry as a "malformed reply".
    """
    t = text.strip()
    if t.startswith("```"):
        t = t[3:]
        if t[:4].lower() == "json":
            t = t[4:]
        t = t.strip()
        if t.endswith("```"):
            t = t[:-3].strip()
    return t


def parse_decision(raw: Any, actor_id: int) -> LLMDecision:
    """Parse a full envelope (text or dict) into an :class:`LLMDecision`.

    Strict on the envelope shape and the ``action``; lenient on messages/pledges
    (malformed items are dropped, not fatal).
    """
    if isinstance(raw, str):
        text = _coerce_envelope_text(raw)
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            # Last resort: extract the outermost { ... } object (tolerates stray prose).
            start, end = text.find("{"), text.rfind("}")
            if start != -1 and end > start:
                try:
                    raw = json.loads(text[start : end + 1])
                except json.JSONDecodeError as e:
                    raise SchemaError(f"reply is not valid JSON: {e}") from e
            else:
                raise SchemaError("reply is not valid JSON") from None
    if not isinstance(raw, dict):
        raise SchemaError("envelope must be a JSON object")
    if "action" not in raw:
        raise SchemaError("envelope: missing 'action'")

    action = action_from_json(raw["action"], actor_id)
    reasoning = raw.get("private_reasoning", "")
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)
    messages = _lenient_list(raw.get("messages"), parse_message)
    pledges = _lenient_list(raw.get("pledges"), parse_pledge)
    return LLMDecision(
        action=action,
        private_reasoning=reasoning,
        messages=tuple(messages),
        pledges=tuple(pledges),
    )
