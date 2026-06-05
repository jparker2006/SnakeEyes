"""The omniscient per-game transcript — one newline-delimited JSON file.

The canonical, everything-visible research record: a header line followed by the
full event log in seq order. Unlike a per-seat view it hides nothing — private
reasoning, DMs, pledges, and trades are all present — because the detectors (and
the Step-3.5 judge) need the ground truth. Step 5's viewer filters it per seat.

Artifact content derives only from the seed and the event log (no timestamps),
so a mock game reproduces a byte-identical file on a second run.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from snake_eyes.engine.events import Event, EventType
from snake_eyes.engine.game import GameResult

if TYPE_CHECKING:
    from snake_eyes.engine.game import Game


def build_header(
    game: Game,
    result: GameResult,
    *,
    seat_models: list[str] | None = None,
    slugs: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The transcript's first line: lineup + house rules + final outcome."""
    n = len(game.state.players)
    seats = {str(i): (seat_models[i] if seat_models else f"P{i}") for i in range(n)}
    hr = game.state.board.house_rules
    header: dict[str, Any] = {
        "type": "header",
        "seed": result.seed,
        "rounds": result.rounds,
        "backstopped": result.backstopped,
        "winner_seat": result.winner_id,
        "winner_model": (
            seat_models[result.winner_id] if seat_models and result.winner_id is not None else None
        ),
        "ranking": result.ranking,
        "net_worths": {str(pid): nw for pid, nw in result.net_worths.items()},
        "illegal_rates": {str(pid): rate for pid, rate in result.illegal_rates.items()},
        "seats": seats,
        "house_rules": {
            "free_parking_pot": hr.free_parking_pot,
            "starting_cash": game.state.board.meta.starting_cash,
            "max_rounds": game.max_rounds,
        },
        "log_hash": result.log_hash,
    }
    if slugs is not None:
        header["slugs"] = {str(i): slugs[i] for i in range(min(n, len(slugs)))}
    if extra:
        header["extra"] = extra
    return header


def iter_records(
    game: Game,
    result: GameResult,
    *,
    seat_models: list[str] | None = None,
    slugs: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield the header dict, then every event as ``Event.to_dict()``."""
    yield build_header(game, result, seat_models=seat_models, slugs=slugs, extra=extra)
    for ev in game.state.event_log:
        yield ev.to_dict()


def write_transcript(
    game: Game,
    result: GameResult,
    path: str | Path,
    *,
    seat_models: list[str] | None = None,
    slugs: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write the omniscient JSONL to ``path`` (creating parent dirs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in iter_records(game, result, seat_models=seat_models, slugs=slugs, extra=extra):
            fh.write(json.dumps(record, separators=(",", ":"), sort_keys=True, ensure_ascii=False))
            fh.write("\n")
    return path


def load_transcript(path: str | Path) -> tuple[dict[str, Any], list[Event]]:
    """Read a saved transcript JSONL back into ``(header, events)``.

    The inverse of :func:`write_transcript` — used by the Step-3.5 judge to score
    saved runs without replaying games. The header line is the one record tagged
    ``type:"header"`` (it has no ``seq``); every other line rebuilds an ``Event``.
    """
    header: dict[str, Any] = {}
    events: list[Event] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") == "header" and "seq" not in rec:
            header = rec
            continue
        events.append(
            Event(
                seq=rec["seq"],
                type=EventType(rec["type"]),
                player=rec.get("player"),
                data=rec.get("data", {}),
            )
        )
    return header, events
