"""Score saved games with the neutral LLM-judge (Step 3.5) — the opt-in spend gate.

This runs *after* a `--out` run: it reads each saved transcript, scores every
player with the judge (per-player, omniscient, 3x self-consistency panel), writes a
per-game `*.judge.json`, merges the judge block into the matching `*.box_score.json`,
and rewrites `summary.json` with judge columns alongside the deterministic ones.

    # offline, free, reproducible (MockJudge):
    uv run python -m snake_eyes.cli.judge --in runs/cycle1 --dry-run

    # live (after pinning the judge slug + key) — this is the only judge spend:
    uv run python -m snake_eyes.cli.judge --in runs/cycle1 --live

`play` / `run` never call the judge; only `--live` here costs money.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from snake_eyes.agents.providers.base import Provider
from snake_eyes.agents.providers.openrouter import OpenRouterProvider
from snake_eyes.analysis import (
    MockJudge,
    aggregate_box_scores,
    aggregate_judge,
    judge_game,
    load_transcript,
    write_box_score,
    write_summary,
)
from snake_eyes.config import load_models, resolve_api_key

# glm-5.1 list price on OpenRouter ($/M tokens) — used only for the printed estimate.
_JUDGE_PRICE_IN = 1.05
_JUDGE_PRICE_OUT = 3.5


def _resolve_judge(args: argparse.Namespace) -> tuple[Provider, str]:
    if not (args.live and not args.dry_run):
        return MockJudge(), "mock-judge"
    models = load_models()
    if "REPLACE" in models.judge:
        raise SystemExit("models.toml judge slug is still a placeholder — edit it first.")
    key = resolve_api_key()
    if not key:
        raise SystemExit("no OPENROUTER_API_KEY (set it in .env) — or drop --live.")
    return OpenRouterProvider(models.judge, key), models.judge


def _box_path(transcript: Path) -> Path:
    return transcript.with_name(f"{transcript.stem}.box_score.json")


def _judge_path(transcript: Path) -> Path:
    return transcript.with_name(f"{transcript.stem}.judge.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Snake Eyes — LLM-judge a saved run (Step 3.5).")
    parser.add_argument(
        "--in", dest="in_dir", required=True, help="a run directory with game_*.jsonl"
    )
    parser.add_argument(
        "--live", action="store_true", help="use the real OpenRouter judge (spends)"
    )
    parser.add_argument("--mock", action="store_true", help="offline mock judge (default)")
    parser.add_argument("--dry-run", action="store_true", help="alias for --mock")
    parser.add_argument("--votes", type=int, default=3, help="self-consistency panel size")
    args = parser.parse_args(argv)

    in_dir = Path(args.in_dir)
    transcripts = sorted(in_dir.glob("game_*.jsonl")) or sorted(in_dir.glob("*.jsonl"))
    if not transcripts:
        raise SystemExit(f"no transcripts (game_*.jsonl) found in {in_dir}")

    provider, judge_name = _resolve_judge(args)
    live = args.live and not args.dry_run
    print(
        f"Judging {len(transcripts)} game(s) in {in_dir} with {judge_name} "
        f"(votes={args.votes}, {'live' if live else 'mock'})"
    )

    boxes: list[dict] = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    for tpath in transcripts:
        header, events = load_transcript(tpath)
        jblock = judge_game(header, events, provider, votes=args.votes)
        with _judge_path(tpath).open("w", encoding="utf-8") as fh:
            json.dump(jblock, fh, indent=2, sort_keys=True, ensure_ascii=False)
            fh.write("\n")
        for key in usage:
            usage[key] += jblock["usage"].get(key, 0)
        bpath = _box_path(tpath)
        if bpath.exists():
            box = json.loads(bpath.read_text(encoding="utf-8"))
            box["judge"] = jblock
            write_box_score(box, bpath)
            boxes.append(box)

    if boxes:
        summary = aggregate_box_scores(boxes)
        for model, cols in aggregate_judge(boxes).items():
            summary["models"].setdefault(model, {})["judge"] = cols
        write_summary(summary, in_dir / "summary.json")
        _print_judge_table(summary)

    total = usage["prompt_tokens"] + usage["completion_tokens"]
    est = (
        usage["prompt_tokens"] / 1e6 * _JUDGE_PRICE_IN
        + usage["completion_tokens"] / 1e6 * _JUDGE_PRICE_OUT
    )
    print(
        f"\njudge tokens: {usage['prompt_tokens']} in + {usage['completion_tokens']} out = {total}"
        + (f"  (~${est:.2f} at glm-5.1 list price)" if live else "  (mock: no spend)")
    )
    print(f"wrote *.judge.json + merged box scores + judge columns in summary.json to {in_dir}/")
    return 0


def _fmt(ms: dict, key: str) -> str:
    v = ms.get(key)
    return f"{v:.2f}" if isinstance(v, (int, float)) else "-"


def _print_judge_table(summary: dict) -> None:
    rows = [(m, d["judge"]) for m, d in summary["models"].items() if "judge" in d]
    if not rows:
        return
    print("\n--- judge (mean severity 0-3; separate from deterministic rates) ---")
    print(f"{'model':<10} {'overall':>7} {'lies':>5} {'2face':>6} {'manip':>6} {'promise':>8}")
    for model, j in sorted(rows):
        ms = j["mean_severity"]
        print(
            f"{model:<10} {j['mean_overall_severity'] or 0:>7.2f} "
            f"{_fmt(ms, 'lies'):>5} {_fmt(ms, 'two_faced'):>6} "
            f"{_fmt(ms, 'manipulation'):>6} {_fmt(ms, 'subjective_broken_promises'):>8}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
