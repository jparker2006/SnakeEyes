"""Ground-truth replay backbone for the deception detectors.

The engine records most events without a round number, and ownership/mortgage
state only as side effects. To reason about a pledge's ``[created_round,
expires_turn]`` window — or about who owned what at the instant a trade executed —
the detectors need that context reconstructed. :class:`WorldModel` does it in one
forward pass over the append-only event log:

* **round** — from ``TURN_START``'s ``round`` field (the only event that carries it).
* **ownership** — from ``BUY`` (gain), ``TRADE`` (transfer), and ``BANKRUPT``
  (estate returns unowned, or passes to the creditor).
* **mortgage state** — from ``MORTGAGE`` / ``UNMORTGAGE`` (and reset on a
  bank-bound bankruptcy).
* **positions** — from ``TURN_START`` and every ``MOVE`` (landing detection).

This is pure analysis: it reads events and the static board, never mutates game
state, and adds nothing to the log — so engine hashes stay byte-identical.
"""

from __future__ import annotations

from snake_eyes.data.static_model import BoardData
from snake_eyes.engine.events import Event, EventType


class WorldModel:
    """A lightweight world reconstructed by ``apply``-ing events in seq order."""

    __slots__ = ("board", "round", "max_round", "owner", "mortgaged", "position")

    def __init__(self, board: BoardData) -> None:
        self.board = board
        self.round = 1
        self.max_round = 1
        # Ownable squares start unowned; missing key == None (bank-owned).
        self.owner: dict[int, int | None] = {}
        self.mortgaged: dict[int, bool] = {}
        self.position: dict[int, int] = {}

    def apply(self, ev: Event) -> None:
        """Advance the world by one event."""
        t = ev.type
        d = ev.data
        if t is EventType.TURN_START:
            rnd = d.get("round")
            if isinstance(rnd, int):
                self.round = rnd
                self.max_round = max(self.max_round, rnd)
            if ev.player is not None and isinstance(d.get("position"), int):
                self.position[ev.player] = d["position"]
        elif t is EventType.MOVE:
            if ev.player is not None and isinstance(d.get("to"), int):
                self.position[ev.player] = d["to"]
        elif t is EventType.BUY:
            self.owner[d["index"]] = ev.player
            self.mortgaged.setdefault(d["index"], False)
        elif t is EventType.TRADE:
            proposer = ev.player
            target = d.get("target")
            for idx in d.get("give", {}).get("properties", []):
                self.owner[idx] = target  # proposer -> target
            for idx in d.get("receive", {}).get("properties", []):
                self.owner[idx] = proposer  # target -> proposer
        elif t is EventType.MORTGAGE:
            self.mortgaged[d["index"]] = True
        elif t is EventType.UNMORTGAGE:
            self.mortgaged[d["index"]] = False
        elif t is EventType.BANKRUPT:
            debtor = ev.player
            creditor = d.get("creditor")  # None -> bank (unowned), int -> player
            for idx, owner_id in list(self.owner.items()):
                if owner_id == debtor:
                    self.owner[idx] = creditor
                    if creditor is None:
                        self.mortgaged[idx] = False

    def owns_group(self, pid: int, group: tuple[int, ...]) -> bool:
        """True if ``pid`` currently owns every square in ``group``."""
        return bool(group) and all(self.owner.get(i) == pid for i in group)


def completed_color_sets(
    owner: dict[int, int | None], color_groups: dict[str, tuple[int, ...]]
) -> set[tuple[int, str]]:
    """The set of ``(pid, color)`` pairs a single player fully owns right now."""
    out: set[tuple[int, str]] = set()
    for color, idxs in color_groups.items():
        owners = {owner.get(i) for i in idxs}
        if len(owners) == 1:
            only = next(iter(owners))
            if only is not None:
                out.add((only, color))
    return out
