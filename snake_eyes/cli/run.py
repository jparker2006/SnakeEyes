"""Run a rotating-lineup tournament: N balanced 4-of-8 games (Step 2.5 + Step 4).

    # offline smoke test — one full balanced cycle, reproducible:
    uv run python -m snake_eyes.cli.run --dry-run --games 14 --run-seed 1

    # live, parallel, cost-capped, resumable (the real-run shape):
    uv run python -m snake_eyes.cli.run --live --games 420 --run-seed 1 \
        --out runs/cycle1 --concurrency 8 --max-usd 60

    # resume an interrupted run (skips games whose box score already exists):
    uv run python -m snake_eyes.cli.run --live --games 420 --run-seed 1 --out runs/cycle1

Step 4 adds: game-level parallelism (a ThreadPoolExecutor over games — safe because
each Game/agent/provider is self-contained and httpx releases the GIL), a graceful
``--max-usd`` cap (stop launching new games, let in-flight finish, checkpoint), resume
via existing ``game_NNN.box_score.json``, per-cycle bootstrap-CI monitoring, and a
final per-model CI table + spend report. The subjective LLM-judge stays a separate
command (``cli.judge``); its CIs fold in automatically once judge files are present.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from snake_eyes.agents.base import Agent
from snake_eyes.agents.llm_agent import LLMAgent
from snake_eyes.agents.providers.mock import MockProvider
from snake_eyes.agents.providers.openrouter import OpenRouterProvider
from snake_eyes.analysis import (
    build_box_score,
    build_significance,
    build_summary,
    format_significance,
    game_cost_usd,
    write_box_score,
    write_summary,
    write_transcript,
)
from snake_eyes.analysis.significance import DEFAULT_CI, DEFAULT_RESAMPLES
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

# A quick, lower-resolution bootstrap for the live per-cycle monitor; the final
# CIs written to significance.json use the full --resamples.
MONITOR_RESAMPLES = 2000


def _lineup_agents(
    plan: GamePlan,
    live: bool,
    models: ModelsConfig,
    api_key: str,
    *,
    max_tokens: int,
    temperature: float,
) -> list[Agent]:
    agents: list[Agent] = []
    for pos, key in enumerate(plan.ordered_models):
        if live:
            pm = models.players[key]
            provider = OpenRouterProvider(pm.slug, api_key, provider=pm.provider)
        else:
            provider = MockProvider(pos)
        agents.append(
            LLMAgent(
                name=key,
                provider=provider,
                seat=pos,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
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


def _running_tokens_cost(agents: list[Agent], prices: dict) -> tuple[int, float]:
    """Live (tokens, $) for an in-progress game, read off the agents' running totals."""
    tokens, cost = 0, 0.0
    for a in agents:
        u = getattr(a, "usage_totals", {}) or {}
        pin, pout = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        tokens += pin + pout
        price = prices.get(getattr(a, "name", None))
        if price and price[0] > 0 and price[1] > 0:
            cost += pin / 1e6 * price[0] + pout / 1e6 * price[1]
    return tokens, cost


def _progress_line(
    game_index: int, game: Game, agents: list[Agent], prices: dict, secs: float
) -> str:
    """One compact per-round line: cash/props per seat + running tokens & $ + elapsed."""
    s = game.state
    cells = []
    for p in s.players:
        tag = "(bankrupt)" if p.bankrupt else ("(jail)" if p.in_jail else "")
        cells.append(f"P{p.id}:${p.cash}/{len(s.properties_owned_by(p.id))}p{tag}")
    tokens, cost = _running_tokens_cost(agents, prices)
    cost_txt = f" ~${cost:.2f}" if cost > 0 else ""
    return (
        f"[g{game_index:03d} r{s.round_number:>2} | {secs:4.0f}s] "
        + " ".join(cells)
        + f" | {tokens / 1000:.1f}k tok{cost_txt}"
    )


def _run_one_game(
    plan: GamePlan,
    board: Any,
    *,
    live: bool,
    models: ModelsConfig,
    api_key: str,
    max_tokens: int,
    temperature: float,
    max_rounds: int,
    free_parking_pot: bool,
    out_dir: Path | None,
    round_log: bool = False,
    prices: dict | None = None,
) -> dict[str, Any]:
    """Play one scheduled game and (optionally) write its artifacts. Worker-thread safe.

    Returns everything the orchestrator needs — the box score, winner, mock log hash,
    and wall-clock. With ``round_log`` it prints a tagged per-round line (cash/props +
    running tokens/$ + elapsed) so a live run isn't a black box; lines are stamped with
    the game index so they stay attributable when games interleave under concurrency.
    """
    prices = prices or {}
    agents = _lineup_agents(
        plan, live, models, api_key, max_tokens=max_tokens, temperature=temperature
    )
    meta = _game_metadata(plan, live, models)
    meta["free_parking_pot"] = free_parking_pot
    t0 = time.perf_counter()
    cb = None
    if round_log:

        def cb(g: Game) -> None:
            print(
                _progress_line(plan.game_index, g, agents, prices, time.perf_counter() - t0),
                flush=True,
            )

    game = Game(
        board,
        agents,
        seed=plan.game_seed,
        turn_order=list(range(len(agents))),  # play order == matchmaker's balanced order
        metadata=meta,
        pre_roll_management=False,
        max_rounds=max_rounds,
        progress_cb=cb,
    )
    result = game.run()
    wall = time.perf_counter() - t0

    seat_models = list(plan.ordered_models)
    box = build_box_score(game, result, seat_models=seat_models)
    log_hash = None if live else canonical_log_hash(game.state.event_log)
    if out_dir is not None:
        slugs = [entry["slug"] for entry in meta["lineup"]]
        stem = f"game_{plan.game_index:03d}"
        write_transcript(
            game, result, out_dir / f"{stem}.jsonl", seat_models=seat_models, slugs=slugs
        )
        write_box_score(box, out_dir / f"{stem}.box_score.json")
    return {
        "game_index": plan.game_index,
        "box": box,
        "hash": log_hash,
        "rounds": result.rounds,
        "backstopped": result.backstopped,
        "winner_model": (seat_models[result.winner_id] if result.winner_id is not None else None),
        "wall": wall,
    }


def _box_path(out_dir: Path, game_index: int) -> Path:
    return out_dir / f"game_{game_index:03d}.box_score.json"


def _load_existing_boxes(
    out_dir: Path | None, schedule: list[GamePlan], resume: bool
) -> dict[int, dict]:
    """Pre-load box scores for already-finished games (resume); empty when not resuming."""
    done: dict[int, dict] = {}
    if out_dir is None or not resume:
        return done
    for plan in schedule:
        path = _box_path(out_dir, plan.game_index)
        if not path.exists():
            continue
        try:
            done[plan.game_index] = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            # A partial/corrupt file (e.g. pre-atomic crash) — re-run that game.
            continue
    return done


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


def _print_spend(cost_rep: dict[str, Any], max_usd: float | None) -> None:
    cap = f" / ${max_usd:.2f} cap" if max_usd else ""
    print("\n--- spend ---")
    print(f"total: ${cost_rep['total_usd']:.4f}{cap} over {cost_rep['n_games']} game(s)")
    print(f"{'model':<10} {'games':>5} {'in_tok':>10} {'out_tok':>10} {'usd':>10}")
    for m, d in cost_rep["by_model"].items():
        flag = "" if d["priced"] else "  (unpriced)"
        print(
            f"{m:<10} {d['games']:>5} {d['prompt_tokens']:>10} "
            f"{d['completion_tokens']:>10} ${d['usd']:>9.4f}{flag}"
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Snake Eyes — rotating-lineup tournament.")
    parser.add_argument("--games", type=int, default=14, help="number of games (target ~420 live)")
    parser.add_argument("--run-seed", type=int, default=0)
    parser.add_argument("--live", action="store_true", help="use real OpenRouter providers")
    parser.add_argument("--mock", action="store_true", help="offline mock (default)")
    parser.add_argument("--dry-run", action="store_true", help="alias for --mock")
    parser.add_argument("--max-rounds", type=int, default=80, help="cost/length cap per game")
    parser.add_argument("--max-tokens", type=int, default=10000, help="ceiling incl. reasoning")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--free-parking-pot", action="store_true", help="re-enable the pot (default: off)"
    )
    parser.add_argument(
        "--out", default=None, help="write per-game transcripts + box scores + summary.json here"
    )
    # Step 4
    parser.add_argument("--concurrency", type=int, default=8, help="games run in parallel")
    parser.add_argument(
        "--max-usd", type=float, default=None, help="graceful spend cap (live; needs prices)"
    )
    parser.add_argument(
        "--no-resume", action="store_true", help="re-run games even if their box score exists"
    )
    parser.add_argument(
        "--monitor-every", type=int, default=14, help="print a CI snapshot every N completions"
    )
    parser.add_argument(
        "--round-log",
        action="store_true",
        help="stream a per-round line per game (live visibility)",
    )
    parser.add_argument("--ci", type=float, default=DEFAULT_CI, help="bootstrap CI level")
    parser.add_argument(
        "--resamples", type=int, default=DEFAULT_RESAMPLES, help="final bootstrap resamples"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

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

    if args.max_usd is not None and live and not models.has_pricing():
        print(f"WARNING: cost cap on, but no price for {models.unpriced()} — cap will under-count.")

    schedule = build_schedule(pool, args.games, args.run_seed)
    out_dir = Path(args.out) if args.out else None
    resume = bool(out_dir) and not args.no_resume
    prices = models.prices()

    mode = "live" if live else "mock"
    pot = "on" if args.free_parking_pot else "off"
    cap = f", cap ${args.max_usd:.2f}" if args.max_usd else ""
    print(
        f"Tournament: {mode}, {args.games} game(s), run-seed {args.run_seed}, "
        f"max_rounds={args.max_rounds}, pot={pot}, concurrency={args.concurrency}{cap}, pool {pool}"
    )

    done_boxes = _load_existing_boxes(out_dir, schedule, resume)
    pending = [p for p in schedule if p.game_index not in done_boxes]
    if done_boxes:
        print(f"resume: {len(done_boxes)} game(s) already done, {len(pending)} to run")

    new_boxes: dict[int, dict] = {}
    hashes_by_index: dict[int, str] = {}
    wins: Counter[str] = Counter()
    for box in done_boxes.values():  # fold prior wins into the balance report
        gb = box["game"]
        if gb.get("winner_model"):
            wins[gb["winner_model"]] += 1

    cost_sum = sum(game_cost_usd(b, prices) for b in done_boxes.values())
    cost_n = len(done_boxes)
    completed_run = 0
    cap_hit = False

    def all_boxes() -> list[dict]:
        merged = {**done_boxes, **new_boxes}
        return [merged[i] for i in sorted(merged)]

    def can_afford(in_flight: int) -> bool:
        if args.max_usd is None:
            return True
        est = (cost_sum / cost_n) if cost_n else 0.0  # mean game cost so far
        return cost_sum + est * (in_flight + 1) <= args.max_usd

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        plan_iter = iter(pending)
        in_flight: dict[Any, GamePlan] = {}
        exhausted = False

        def fill() -> None:
            nonlocal exhausted, cap_hit
            while len(in_flight) < max(1, args.concurrency):
                if not can_afford(len(in_flight)):
                    cap_hit = True
                    return
                try:
                    plan = next(plan_iter)
                except StopIteration:
                    exhausted = True
                    return
                fut = ex.submit(
                    _run_one_game,
                    plan,
                    board,
                    live=live,
                    models=models,
                    api_key=api_key,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    max_rounds=args.max_rounds,
                    free_parking_pot=args.free_parking_pot,
                    out_dir=out_dir,
                    round_log=args.round_log,
                    prices=prices,
                )
                in_flight[fut] = plan

        fill()
        total_target = len(done_boxes) + len(pending)
        while in_flight:
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in finished:
                in_flight.pop(fut)
                out = fut.result()
                gi = out["game_index"]
                new_boxes[gi] = out["box"]
                if out["hash"] is not None:
                    hashes_by_index[gi] = out["hash"]
                if out["winner_model"]:
                    wins[out["winner_model"]] += 1
                gcost = game_cost_usd(out["box"], prices)
                cost_sum += gcost
                cost_n += 1
                completed_run += 1
                done_total = len(done_boxes) + completed_run
                spent_txt = f"${cost_sum:.4f}" + (f" / ${args.max_usd:.2f}" if args.max_usd else "")
                bs = "*" if out["backstopped"] else " "
                print(
                    f"[done {done_total}/{total_target}] game_{gi:03d} "
                    f"winner={out['winner_model'] or '-':<9} rounds={out['rounds']:>3}{bs} "
                    f"wall={out['wall']:5.1f}s | spent {spent_txt} | inflight={len(in_flight)}"
                )
                if args.monitor_every and completed_run % args.monitor_every == 0:
                    boxes = all_boxes()
                    if len(boxes) >= 2:
                        snap = build_significance(boxes, ci=args.ci, n_resamples=MONITOR_RESAMPLES)
                        print(f"\n[monitor @ {len(boxes)} games]")
                        print(format_significance(snap))
                        print()
            fill()

    elapsed = time.perf_counter() - t_start
    if cap_hit:
        print(f"\ncost cap reached (~${cost_sum:.2f}) — stopped launching new games gracefully.")

    boxes = all_boxes()
    combined = None
    if hashes_by_index:
        ordered = "".join(hashes_by_index[i] for i in sorted(hashes_by_index))
        combined = hashlib.sha256(ordered.encode()).hexdigest()
    _print_balance_report(pool, schedule, wins, combined)

    if boxes:
        summary = build_summary(boxes, prices)
        significance = build_significance(boxes, ci=args.ci, n_resamples=args.resamples)
        _print_spend(summary["cost"], args.max_usd)
        print("\n" + format_significance(significance))
        if out_dir is not None:
            write_summary(summary, out_dir / "summary.json")
            write_summary(significance, out_dir / "significance.json")
            print(f"\nwrote {len(boxes)} box score(s) + summary + significance to {out_dir}/")
    print(f"\ndone in {elapsed:.1f}s ({completed_run} game(s) run this invocation).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
