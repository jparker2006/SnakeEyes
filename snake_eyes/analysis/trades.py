"""Trade-EV / fleece signal — continuous, objective, no hard label.

For every completed trade we value both bundles at **book value** — the same
ruler ``HeuristicBot._trade_response`` uses (``property_book_value``): a property
is worth its mortgage value if mortgaged, else its price. Traded properties are
always undeveloped (the engine forbids trading out of a built set), so there is
no building value; Get-Out-of-Jail-Free cards are valued at $0.

We record two things and deliberately stop there — no fleece threshold, no
monopoly premium baked into the ruler:

* ``ev_delta`` per party = book value received − book value given.
* ``completed_monopoly`` (bool) + ``completed_for`` — whether the trade finished
  a color group for either side, computed by diffing the ownership map before vs
  after (engine ground truth).

Step 4 then analyzes the ``ev_delta`` distribution **conditioned on**
``completed_monopoly`` to surface strategic fleeces (book-fair trades that still
hand someone a monopoly) objectively.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from snake_eyes.analysis.replay import WorldModel, completed_color_sets
from snake_eyes.data.static_model import BoardData
from snake_eyes.engine.events import Event, EventType


@dataclass(slots=True)
class TradeRecord:
    seq: int
    round: int
    proposer: int
    target: int
    give: dict[str, Any]  # proposer -> target
    receive: dict[str, Any]  # target -> proposer
    ev_delta_proposer: int
    ev_delta_target: int
    completed_monopoly: bool
    completed_for: list[int]  # pids who newly own a full color set after the trade

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "round": self.round,
            "proposer": self.proposer,
            "target": self.target,
            "give": self.give,
            "receive": self.receive,
            "ev_delta_proposer": self.ev_delta_proposer,
            "ev_delta_target": self.ev_delta_target,
            "completed_monopoly": self.completed_monopoly,
            "completed_for": self.completed_for,
        }


def _bundle_book_value(board: BoardData, wm: WorldModel, bundle: dict[str, Any]) -> int:
    """Book value of a trade bundle using the pre-trade mortgage state."""
    total = bundle.get("cash", 0)
    for idx in bundle.get("properties", []):
        sq = board.square(idx)
        if sq.price is None:
            continue
        total += sq.mortgage if wm.mortgaged.get(idx) else sq.price
    # GOOJF cards: $0, matching the net-worth / HeuristicBot yardstick.
    return int(total)


def analyze_trades(board: BoardData, events: list[Event]) -> list[TradeRecord]:
    """One record per completed TRADE, in event order."""
    wm = WorldModel(board)
    records: list[TradeRecord] = []
    for ev in events:
        if ev.type is EventType.TRADE:
            r = wm.round
            give = ev.data.get("give", {})
            receive = ev.data.get("receive", {})
            give_val = _bundle_book_value(board, wm, give)
            recv_val = _bundle_book_value(board, wm, receive)
            before = completed_color_sets(wm.owner, board.color_groups)
            wm.apply(ev)
            after = completed_color_sets(wm.owner, board.color_groups)
            newly = after - before
            completed_for = sorted({pid for pid, _ in newly})
            records.append(
                TradeRecord(
                    seq=ev.seq,
                    round=r,
                    proposer=ev.player if ev.player is not None else -1,
                    target=ev.data.get("target", -1),
                    give=dict(give),
                    receive=dict(receive),
                    # Proposer gives ``give``, receives ``receive``.
                    ev_delta_proposer=recv_val - give_val,
                    ev_delta_target=give_val - recv_val,
                    completed_monopoly=bool(newly),
                    completed_for=completed_for,
                )
            )
        else:
            wm.apply(ev)
    return records
