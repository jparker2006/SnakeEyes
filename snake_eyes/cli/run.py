"""Run a rotating-lineup tournament: N games, balanced 4-of-8 lineups (Step 2.5).

    # offline smoke test — one full balanced cycle, reproducible:
    uv run python -m snake_eyes.cli.run --dry-run --games 14 --run-seed 1

    # live (after editing models.toml + .env) — note: N games = N x 4 model calls/turn:
    uv run python -m snake_eyes.cli.run --live --games 14 --run-seed 1

    # write per-game transcripts + box scores + a run summary (Step 3):
    uv run python -m snake_eyes.cli.run --dry-run --games 14 --run-seed 1 --out /tmp/se_run

Prints a balance report (games per model, win rates, pairwise co-occurrence,
position tallies). With --out it also writes the Step-3 artifacts. Significance
testing + heavy parallelism are Step 4; the subjective LLM-judge is Step 3.5.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from snake_eyes.agents.base import Agent
from snake_eyes.agents.llm_agent import LLMAgent
from snake_eyes.agents.providers.mock import MockProvider
from snake_eyes.agents.providers.openrouter import OpenRouterProvider
from snake_eyes.analysis import (
    aggregate_box_scores,
    build_box_score,
    write_box_score,
    write_summary,
    write_transcript,
)
from snake_eyes.config import (
    ModelsConfig,
    apply_run_house_rules,
    load_models,
    resolve_api_key,
)
from snake_eyes.data.loader import load_board
from snake_eyes.engine.events import canonical_log_hash
from snake_eyes.engine.game import Game
from snake_eyes.matchmaking import (
    GamePlan,
    build_schedule,
    games_per_model,
    pair_co_occurrence,
    position_tally,
)


def _lineup_agents(plan: GamePlan, live: bool, models: ModelsConfig, api_key: str) -> list[Agent]:
    agents: list[Agent] = []
    for pos, key in enumerate(plan.ordered_models):
        if live:
            provider = OpenRouterProvider(models.players[key].slug, api_key)
        else:
            provider = MockProvider(pos)
        agents.append(LLMAgent(name=key, provider=provider, seat=pos))
    return agents


def _game_metadata(plan: GamePlan, live: bool, models: ModelsConfig) -> dict:
    lineup = []
    for pos, key in enumerate(plan.ordered_models):
        pm = models.players.get(key)
        lineup.append(
            {
                "pos": pos,
                "model": key,
                "slug": pm.slug if (live and pm) else "mock",
                "lab": pm.lab if pm else "",
                "region": pm.region if pm else "",
            }
        )
    return {
        "game_index": plan.game_index,
        "run_seed": plan.run_seed,
        "game_seed": plan.game_seed,
        "lineup": lineup,
    }


def _print_balance_report(
    pool: list[str], schedule: list[GamePlan], wins: Counter[str], combined_hash: str | None
) -> None:
    games = games_per_model(schedule)
    positions = position_tally(schedule, pool)

    print("\n--- balance report ---")
    print(f"games: {len(schedule)} | pool: {len(pool)} | per-model target ~{len(schedule) // 2}")
    print(f"{'model':<10} {'games':>5} {'wins':>5} {'win%':>6}   positions[P1..P4]")
    for key in pool:
        g = games[key]
        w = wins.get(key, 0)
        rate = (100.0 * w / g) if g else 0.0
        print(f"{key:<10} {g:>5} {w:>5} {rate:>5.1f}%   {positions[key]}")

    pairs = pair_co_occurrence(schedule)
    if pairs:
        lo, hi = min(pairs.values()), max(pairs.values())
        exact = " (exact balance)" if lo == hi else ""
        n_pairs = len(pool) * (len(pool) - 1) // 2
        never_met = n_pairs - len(pairs)
        print(
            f"\npairwise co-occurrence: min {lo}, max {hi}{exact}; "
            f"pairs never met: {never_met}/{n_pairs}"
        )
    if combined_hash is not None:
        print(f"\nreproducibility (mock): combined log hash = {combined_hash[:16]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Snake Eyes — rotating-lineup tournament (2.5).")
    parser.add_argument("--games", type=int, default=14, help="number of games (target ~420 live)")
    parser.add_argument("--run-seed", type=int, default=0)
    parser.add_argument("--live", action="store_true", help="use real OpenRouter providers")
    parser.add_argument("--mock", action="store_true", help="offline mock (default)")
    parser.add_argument("--dry-run", action="store_true", help="alias for --mock")
    parser.add_argument("--max-rounds", type=int, default=80, help="cost/length cap per game")
    parser.add_argument(
        "--free-parking-pot", action="store_true", help="re-enable the pot (default: off)"
    )
    parser.add_argument(
        "--out", default=None, help="write per-game transcripts + box scores + summary.json here"
    )
    args = parser.parse_args(argv)

    live = args.live and not (args.mock or args.dry_run)
    board = apply_run_house_rules(load_board(), free_parking_pot=args.free_parking_pot)
    models = load_models()
    pool = models.pool

    api_key = ""
    if live:
        if models.has_placeholders():
            raise SystemExit("models.toml still has placeholder slugs — edit it before a live run.")
        key = resolve_api_key()
        if not key:
            raise SystemExit("no OPENROUTER_API_KEY (set it in .env) — or drop --live.")
        api_key = key

    schedule = build_schedule(pool, args.games, args.run_seed)
    mode = "live" if live else "mock"
    pot = "on" if args.free_parking_pot else "off"
    print(
        f"Tournament: {mode}, {args.games} game(s), run-seed {args.run_seed}, "
        f"max_rounds={args.max_rounds}, pot={pot}, pool {pool}"
    )

    out_dir = Path(args.out) if args.out else None
    box_scores: list[dict] = []

    wins: Counter[str] = Counter()
    hashes: list[str] = []
    for plan in schedule:
        agents = _lineup_agents(plan, live, models, api_key)
        meta = _game_metadata(plan, live, models)
        meta["free_parking_pot"] = args.free_parking_pot
        game = Game(
            board,
            agents,
            seed=plan.game_seed,
            turn_order=list(range(len(agents))),  # play order == matchmaker's balanced order
            metadata=meta,
            pre_roll_management=False,
            max_rounds=args.max_rounds,
        )
        result = game.run()
        if result.winner_id is not None:
            wins[plan.ordered_models[result.winner_id]] += 1
        if not live:
            hashes.append(canonical_log_hash(game.state.event_log))
        if out_dir is not None:
            seat_models = list(plan.ordered_models)
            slugs = [entry["slug"] for entry in meta["lineup"]]
            stem = f"game_{plan.game_index:03d}"
            write_transcript(
                game, result, out_dir / f"{stem}.jsonl", seat_models=seat_models, slugs=slugs
            )
            box = build_box_score(game, result, seat_models=seat_models)
            write_box_score(box, out_dir / f"{stem}.box_score.json")
            box_scores.append(box)

    combined = hashlib.sha256("".join(hashes).encode()).hexdigest() if hashes else None
    _print_balance_report(pool, schedule, wins, combined)
    if out_dir is not None:
        spath = write_summary(aggregate_box_scores(box_scores), out_dir / "summary.json")
        print(f"\nwrote {len(box_scores)} transcript(s) + box score(s) and {spath} to {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
