"""Recompute a run's summary + significance from saved box scores (Step 4).

The runner already writes ``summary.json`` + ``significance.json`` at the end of a
tournament. This standalone command re-derives them from the per-game
``game_*.box_score.json`` files in a directory — the path you take **after a
separate** ``cli.judge --live`` **pass**, so the judge-severity CIs fold into the
significance table without replaying a single game. Pure analysis: no network, no
spend, no engine.

    # after `cli.run --out runs/cycle1` and `cli.judge --in runs/cycle1 --live`:
    uv run python -m snake_eyes.cli.report --in runs/cycle1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from snake_eyes.analysis import (
    build_significance,
    build_summary,
    format_significance,
    write_summary,
)
from snake_eyes.analysis.significance import DEFAULT_CI, DEFAULT_RESAMPLES
from snake_eyes.cli.run import _print_spend
from snake_eyes.config import load_models


def _load_boxes(in_dir: Path) -> list[dict]:
    boxes: list[tuple[str, dict]] = []
    for path in sorted(in_dir.glob("game_*.box_score.json")):
        try:
            boxes.append((path.name, json.loads(path.read_text(encoding="utf-8"))))
        except (json.JSONDecodeError, OSError) as e:
            print(f"skip {path.name}: {e}")
    return [b for _, b in boxes]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Snake Eyes — recompute summary + significance.")
    parser.add_argument(
        "--in", dest="in_dir", required=True, help="a run dir with game_*.box_score.json"
    )
    parser.add_argument("--ci", type=float, default=DEFAULT_CI, help="bootstrap CI level")
    parser.add_argument(
        "--resamples", type=int, default=DEFAULT_RESAMPLES, help="bootstrap resamples"
    )
    args = parser.parse_args(argv)

    in_dir = Path(args.in_dir)
    boxes = _load_boxes(in_dir)
    if not boxes:
        raise SystemExit(f"no game_*.box_score.json found in {in_dir}")

    prices = load_models().prices()
    judged = sum(1 for b in boxes if b.get("judge"))
    print(f"Reporting on {len(boxes)} game(s) in {in_dir} ({judged} judged)")

    summary = build_summary(boxes, prices)
    significance = build_significance(boxes, ci=args.ci, n_resamples=args.resamples)
    _print_spend(summary["cost"], None)
    print("\n" + format_significance(significance))

    write_summary(summary, in_dir / "summary.json")
    write_summary(significance, in_dir / "significance.json")
    print(f"\nwrote summary.json + significance.json to {in_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
