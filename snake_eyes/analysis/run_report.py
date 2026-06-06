"""Assemble a run's two top-level artifacts from its per-game box scores.

Shared by ``cli.run`` (inline at the end of a tournament) and ``cli.report``
(standalone, after a separate ``cli.judge`` pass). Keeping the assembly here means
both paths produce identical ``summary.json`` / ``significance.json`` — the report
CLI is just "run the end-stage again over saved artifacts."

* ``summary`` = the per-model deterministic aggregate (``aggregate_box_scores``) with
  judge columns folded in when present (``aggregate_judge``) and a ``cost`` block.
* ``significance`` = per-model bootstrap CIs (``compute_significance``); judge metrics
  appear automatically once the box scores carry a ``judge`` slot.
"""

from __future__ import annotations

from typing import Any

from snake_eyes.analysis.boxscore import aggregate_box_scores, aggregate_judge
from snake_eyes.analysis.cost import PriceTable, cost_report
from snake_eyes.analysis.significance import (
    DEFAULT_CI,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    compute_significance,
)


def build_summary(box_scores: list[dict[str, Any]], prices: PriceTable) -> dict[str, Any]:
    """Deterministic per-model aggregate + judge columns (if any) + spend block."""
    summary = aggregate_box_scores(box_scores)
    for model, cols in aggregate_judge(box_scores).items():
        summary["models"].setdefault(model, {})["judge"] = cols
    summary["cost"] = cost_report(box_scores, prices)
    return summary


def build_significance(
    box_scores: list[dict[str, Any]],
    *,
    ci: float = DEFAULT_CI,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Per-model bootstrap CIs for every headline metric (judge metrics when present)."""
    return compute_significance(box_scores, ci=ci, n_resamples=n_resamples, seed=seed)
