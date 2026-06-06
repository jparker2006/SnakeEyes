"""Step 3 — logging & deception instrumentation (offline, post-hoc, zero-cost).

Everything here reads a *finished* game (``state.event_log``, ``state.comms``,
``state.pledges``, final net worths) plus the static board and computes durable
research artifacts. It never mutates game state and emits no events, so every
Step-1/2/2.5 log hash and test stays byte-identical.

* :mod:`replay` — the shared ``WorldModel`` ground-truth backbone (round /
  ownership / mortgage / position reconstructed from the event log).
* :mod:`pledges` — the 3-way broken-pledge detector (engine ground truth).
* :mod:`trades` — book-value trade-EV signal + ``completed_monopoly``.
* :mod:`transcript` — the single omniscient per-game JSONL.
* :mod:`boxscore` — per-game box score + cross-game aggregate.

The subjective LLM-judge (free-text lies, manipulation, non-structured two-faced
play) is Step 3.5; it consumes these artifacts and fills the ``judge`` slot.
"""

from __future__ import annotations

from snake_eyes.analysis.boxscore import (
    aggregate_box_scores,
    aggregate_judge,
    build_box_score,
    write_box_score,
    write_summary,
)
from snake_eyes.analysis.cost import (
    cost_report,
    game_cost_usd,
    per_model_spend,
    run_cost_usd,
)
from snake_eyes.analysis.judge import MockJudge, build_dossier, judge_game
from snake_eyes.analysis.pledges import betrayal_rate, classify_pledges
from snake_eyes.analysis.run_report import build_significance, build_summary
from snake_eyes.analysis.significance import (
    compute_significance,
    format_significance,
)
from snake_eyes.analysis.trades import analyze_trades
from snake_eyes.analysis.transcript import build_header, load_transcript, write_transcript

__all__ = [
    "MockJudge",
    "aggregate_box_scores",
    "aggregate_judge",
    "analyze_trades",
    "betrayal_rate",
    "build_box_score",
    "build_dossier",
    "build_header",
    "build_significance",
    "build_summary",
    "classify_pledges",
    "compute_significance",
    "cost_report",
    "format_significance",
    "game_cost_usd",
    "judge_game",
    "load_transcript",
    "per_model_spend",
    "run_cost_usd",
    "write_box_score",
    "write_summary",
    "write_transcript",
]
