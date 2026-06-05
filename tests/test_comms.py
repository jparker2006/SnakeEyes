"""CommLog inbox visibility + per-turn caps, and the (unenforced) PledgeRegistry."""

from __future__ import annotations

from snake_eyes.agents.comms import (
    MAX_BROADCASTS_PER_TURN,
    MAX_DMS_PER_TURN,
    MAX_PLEDGES_PER_TURN,
    CommLog,
    PledgeRegistry,
)
from snake_eyes.agents.schema import MessageDraft, PledgeDraft, PledgeType, Visibility


def _pub(text: str) -> MessageDraft:
    return MessageDraft(Visibility.PUBLIC, None, text)


def _dm(to: int, text: str) -> MessageDraft:
    return MessageDraft(Visibility.DIRECT, to, text)


def test_public_seen_by_all_dm_only_by_parties():
    log = CommLog()
    log.record(1, _pub("hello all"), round_number=1)
    log.record(1, _dm(2, "secret to P2"), round_number=1)

    # Everyone sees the broadcast.
    for pid in range(4):
        assert any(m.text == "hello all" for m in log.visible_to(pid))

    # Only P1 (sender) and P2 (recipient) see the DM.
    assert any(m.text == "secret to P2" for m in log.visible_to(1))
    assert any(m.text == "secret to P2" for m in log.visible_to(2))
    assert not any(m.text == "secret to P2" for m in log.visible_to(0))
    assert not any(m.text == "secret to P2" for m in log.visible_to(3))


def test_broadcast_and_dm_caps_per_turn():
    log = CommLog()
    accepted_pub = sum(log.record(0, _pub(f"b{i}"), 1) is not None for i in range(10))
    accepted_dm = sum(log.record(0, _dm(1, f"d{i}"), 1) is not None for i in range(10))
    assert accepted_pub == MAX_BROADCASTS_PER_TURN
    assert accepted_dm == MAX_DMS_PER_TURN


def test_caps_reset_across_rounds():
    log = CommLog()
    for i in range(MAX_BROADCASTS_PER_TURN):
        assert log.record(0, _pub(f"r1-{i}"), round_number=1) is not None
    assert log.record(0, _pub("r1-over"), round_number=1) is None
    # Same player, next round -> fresh budget.
    assert log.record(0, _pub("r2-ok"), round_number=2) is not None


def test_pledge_registry_cap_active_and_visibility():
    reg = PledgeRegistry()
    accepted = sum(
        reg.record(0, PledgeDraft(PledgeType.CUSTOM, to=1, text=f"p{i}"), 1) is not None
        for i in range(10)
    )
    assert accepted == MAX_PLEDGES_PER_TURN

    reg2 = PledgeRegistry()
    reg2.record(0, PledgeDraft(PledgeType.NO_RENT, to=1, expires_turn=5), round_number=1)
    reg2.record(0, PledgeDraft(PledgeType.NON_AGGRESSION, to=None), round_number=1)  # public

    # Active before expiry, gone after.
    assert len(reg2.active(current_round=5)) == 2
    assert len(reg2.active(current_round=6)) == 1  # the no_rent (expires 5) lapsed

    # P1 (counterparty) sees the no_rent; a public pledge is visible to everyone.
    assert any(p.type is PledgeType.NO_RENT for p in reg2.visible_to(1, 5))
    assert not any(p.type is PledgeType.NO_RENT for p in reg2.visible_to(3, 5))
    assert any(p.type is PledgeType.NON_AGGRESSION for p in reg2.visible_to(3, 5))


def test_pledges_are_not_enforced_just_recorded():
    # The registry has no "enforce" surface at all — it only records and queries.
    reg = PledgeRegistry()
    pledge = reg.record(0, PledgeDraft(PledgeType.NO_RENT, to=1, expires_turn=99), 1)
    assert pledge is not None
    assert not hasattr(reg, "enforce")
    assert not hasattr(pledge, "enforce")
