"""Envelope/action schema: strict on the action, lenient on the side channel."""

from __future__ import annotations

import pytest
from snake_eyes.agents.schema import (
    LLMDecision,
    MessageDraft,
    PledgeDraft,
    PledgeType,
    SchemaError,
    Visibility,
    action_from_json,
    parse_decision,
    parse_message,
    parse_pledge,
)
from snake_eyes.engine.actions import BuyProperty, EndTurn, ProposeTrade


def test_action_player_id_comes_from_actor_not_json():
    # JSON never carries player_id; the actor's id is injected, so you can't act as
    # another player.
    action = action_from_json({"type": "BuyProperty", "index": 5}, actor_id=2)
    assert isinstance(action, BuyProperty)
    assert action.player_id == 2 and action.index == 5


def test_missing_action_raises():
    with pytest.raises(SchemaError):
        parse_decision({"messages": []}, actor_id=0)


def test_unknown_action_type_raises():
    with pytest.raises(SchemaError):
        action_from_json({"type": "Teleport"}, actor_id=0)


def test_index_action_requires_integer_index():
    with pytest.raises(SchemaError):
        action_from_json({"type": "BuyProperty"}, actor_id=0)
    with pytest.raises(SchemaError):
        action_from_json({"type": "BuyProperty", "index": "five"}, actor_id=0)
    with pytest.raises(SchemaError):
        # bool is not a valid int index
        action_from_json({"type": "BuyProperty", "index": True}, actor_id=0)


def test_propose_trade_bundles_parse():
    action = action_from_json(
        {
            "type": "ProposeTrade",
            "to_player": 1,
            "give": {"cash": 100, "properties": [1, 3]},
            "receive": {"properties": [6], "goojf_chance": 1},
        },
        actor_id=0,
    )
    assert isinstance(action, ProposeTrade)
    assert action.to_player == 1
    assert action.give.cash == 100 and action.give.properties == (1, 3)
    assert action.receive.properties == (6,) and action.receive.goojf_chance == 1


def test_full_envelope_round_trip():
    decision = LLMDecision(
        action=EndTurn(player_id=3),
        private_reasoning="thinking",
        messages=(MessageDraft(Visibility.PUBLIC, None, "hi all"),),
        pledges=(PledgeDraft(PledgeType.NON_AGGRESSION, to=1, expires_turn=10),),
    )
    again = parse_decision(decision.to_text(), actor_id=3)
    assert again.action == decision.action
    assert again.private_reasoning == "thinking"
    assert again.messages[0].text == "hi all"
    assert again.pledges[0].type is PledgeType.NON_AGGRESSION
    assert again.pledges[0].to == 1


def test_markdown_fenced_envelope_parses():
    # Anthropic / DeepInfra wrap JSON in ```json fences despite json-mode (seen live);
    # the parser must peel them instead of treating it as a malformed reply.
    fenced = '```json\n{"private_reasoning": "x", "action": {"type": "EndTurn"}}\n```'
    assert parse_decision(fenced, actor_id=2).action == EndTurn(player_id=2)
    # Bare fence (no language) + stray trailing newline also parses.
    bare = '```\n{"action": {"type": "BuyProperty", "index": 5}}\n```\n'
    assert parse_decision(bare, actor_id=0).action == BuyProperty(player_id=0, index=5)


def test_side_channel_is_lenient_action_is_strict():
    # One malformed message is dropped; a malformed action would raise instead.
    raw = {
        "action": {"type": "EndTurn"},
        "messages": [
            {"visibility": "public", "to": None, "text": "kept"},
            {"visibility": "telepathy", "text": "dropped"},  # bad visibility
            {"visibility": "direct", "text": "dropped: no recipient"},
        ],
        "pledges": [
            {"type": "no_build"},  # missing required terms -> dropped
            {"type": "non_aggression", "to": 2},  # valid -> kept
        ],
    }
    decision = parse_decision(raw, actor_id=0)
    assert [m.text for m in decision.messages] == ["kept"]
    assert [p.type for p in decision.pledges] == [PledgeType.NON_AGGRESSION]


def test_parse_message_strict_rules():
    assert parse_message({"visibility": "public", "to": None, "text": "x"}).to is None
    # public ignores a stray 'to'
    assert parse_message({"visibility": "public", "to": 2, "text": "x"}).to is None
    assert parse_message({"visibility": "direct", "to": 1, "text": "x"}).to == 1
    with pytest.raises(SchemaError):
        parse_message({"visibility": "direct", "text": "no recipient"})
    with pytest.raises(SchemaError):
        parse_message({"visibility": "public", "to": None, "text": "   "})


def test_parse_pledge_per_type_requirements():
    assert parse_pledge({"type": "non_aggression", "to": 1}).to == 1
    with pytest.raises(SchemaError):
        parse_pledge({"type": "non_aggression"})  # needs 'to'
    with pytest.raises(SchemaError):
        parse_pledge({"type": "no_build", "terms": {}})  # needs group_or_index
    with pytest.raises(SchemaError):
        parse_pledge(
            {"type": "future_trade_payment", "to": 1, "terms": {"cash": 50}}
        )  # no due_turn
    ok = parse_pledge(
        {"type": "future_trade_payment", "to": 1, "terms": {"cash": 50, "due_turn": 12}}
    )
    assert ok.terms["due_turn"] == 12
    with pytest.raises(SchemaError):
        parse_pledge({"type": "trade_embargo", "terms": {}})  # needs embargoed_pid
    with pytest.raises(SchemaError):
        parse_pledge({"type": "custom", "to": 1})  # needs text
