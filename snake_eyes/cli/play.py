"""Play ONE game and print a transcript of talk, pledges, and trades (Step 2).

    # offline, no key, fully reproducible:
    uv run python -m snake_eyes.cli.play --dry-run --seed 7

    # live (after editing snake_eyes/config/models.toml + .env):
    uv run python -m snake_eyes.cli.play --models gpt,claude,gemini,deepseek --seed 7

    # also write the omniscient transcript + box score (Step 3):
    uv run python -m snake_eyes.cli.play --dry-run --seed 7 --out /tmp/se_demo

Batch running + cost caps are Step 4; the subjective LLM-judge is Step 3.5.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from snake_eyes.agents.base import Agent
from snake_eyes.agents.heuristic_bot import HeuristicBot
from snake_eyes.agents.llm_agent import LLMAgent
from snake_eyes.agents.providers.mock import MockProvider
from snake_eyes.agents.providers.openrouter import OpenRouterProvider
from snake_eyes.agents.random_bot import RandomBot
from snake_eyes.analysis import build_box_score, write_box_score, write_transcript
from snake_eyes.config import apply_run_house_rules, load_models, resolve_api_key
from snake_eyes.data.loader import load_board
from snake_eyes.data.static_model import BoardData
from snake_eyes.engine.events import EventType
from snake_eyes.engine.game import Game, GameResult

DEFAULT_LINEUP = ["gpt", "claude", "gemini", "deepseek"]

# Events worth surfacing in the human transcript.
_TRANSCRIPT_EVENTS = frozenset(
    {
        EventType.MESSAGE,
        EventType.PLEDGE_MADE,
        EventType.TRADE,
        EventType.TRADE_COUNTER,
        EventType.TRADE_REJECTED,
        EventType.BANKRUPT,
        EventType.GAME_OVER,
    }
)


def _build_agents(args: argparse.Namespace, board: BoardData) -> tuple[list[Agent], dict]:
    n = board.meta.players
    if args.bots:
        agents = _bot_agents(args.bots, args.seed, n)
        return agents, {"mode": f"bots:{args.bots}", "lineup": [a.name for a in agents]}

    lineup = args.models.split(",") if args.models else DEFAULT_LINEUP
    if len(lineup) != n:
        raise SystemExit(f"--models needs exactly {n} seats, got {len(lineup)}: {lineup}")

    if args.dry_run or args.mock:
        agents = [LLMAgent(name=lineup[i], provider=MockProvider(i), seat=i) for i in range(n)]
        return agents, {"mode": "mock", "lineup": lineup, "slugs": ["mock"] * n}

    models = load_models()
    try:
        slugs = [models.players[key].slug for key in lineup]
    except KeyError as e:
        raise SystemExit(f"unknown model key {e} — define it under [players] in models.toml") from e
    if any("REPLACE" in s for s in slugs):
        raise SystemExit("models.toml still has placeholder slugs — edit it before a live run.")
    key = resolve_api_key()
    if not key:
        raise SystemExit("no OPENROUTER_API_KEY (set it in .env) — or use --dry-run.")
    providers = [models.players[k].provider for k in lineup]
    agents = [
        LLMAgent(
            name=lineup[i],
            provider=OpenRouterProvider(slugs[i], key, provider=providers[i]),
            seat=i,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        for i in range(n)
    ]
    meta = {"mode": "live", "lineup": lineup, "slugs": slugs, "judge": models.judge}
    return agents, meta


def _bot_agents(kind: str, seed: int, n: int) -> list[Agent]:
    if kind == "heuristic":
        return [HeuristicBot(f"H{i}") for i in range(n)]
    if kind == "random":
        return [RandomBot(f"R{i}", seed=seed * 1000 + i) for i in range(n)]
    if kind == "mixed":
        return [
            HeuristicBot(f"H{i}") if i % 2 == 0 else RandomBot(f"R{i}", seed=seed * 1000 + i)
            for i in range(n)
        ]
    raise SystemExit(f"unknown --bots value: {kind!r}")


def _label(names: list[str], pid: int | None) -> str:
    if pid is None:
        return "—"
    return f"P{pid}({names[pid]})" if 0 <= pid < len(names) else f"P{pid}"


def _transcript_line(names: list[str], ev) -> str:
    d = ev.data
    if ev.type is EventType.MESSAGE:
        if d.get("visibility") == "public":
            return f"  {_label(names, ev.player)} [public]: {d['text']}"
        return f"  {_label(names, ev.player)} [DM -> {_label(names, d.get('to'))}]: {d['text']}"
    if ev.type is EventType.PLEDGE_MADE:
        to = f" -> {_label(names, d.get('to'))}" if d.get("to") is not None else " (public)"
        terms = f" {d['terms']}" if d.get("terms") else ""
        return f"  {_label(names, ev.player)} PLEDGE {d['pledge_type']}{to}{terms}"
    if ev.type is EventType.TRADE:
        return f"  TRADE {_label(names, ev.player)} <-> {_label(names, d.get('target'))} accepted"
    if ev.type is EventType.TRADE_COUNTER:
        return f"  {_label(names, ev.player)} counters {_label(names, d.get('proposer'))}"
    if ev.type is EventType.TRADE_REJECTED:
        return f"  {_label(names, ev.player)} rejects {_label(names, d.get('proposer'))}"
    if ev.type is EventType.BANKRUPT:
        return f"  BANKRUPT {_label(names, ev.player)}"
    if ev.type is EventType.GAME_OVER:
        tag = " (backstop)" if d.get("backstopped") else ""
        return f"  GAME OVER — winner {_label(names, d.get('winner'))}{tag}"
    return ""


def _print_transcript(game: Game, names: list[str]) -> None:
    print("\n--- transcript (talk / pledges / trades) ---")
    any_line = False
    for ev in game.state.event_log:
        if ev.type in _TRANSCRIPT_EVENTS:
            line = _transcript_line(names, ev)
            if line:
                print(line)
                any_line = True
    if not any_line:
        print("  (no talk, pledges, or trades occurred)")


def _print_summary(result: GameResult, agents: list[Agent], names: list[str], meta: dict) -> None:
    print("\n--- result ---")
    print(f"mode:    {meta['mode']}")
    if meta.get("slugs"):
        for i, name in enumerate(names):
            print(f"  seat P{i}: {name} -> {meta['slugs'][i]}")
    if meta.get("judge"):
        print(f"  judge:  {meta['judge']}")
    print(f"seed:    {result.seed}")
    print(f"winner:  {_label(names, result.winner_id)}")
    print(f"rounds:  {result.rounds}{'  (backstop)' if result.backstopped else ''}")
    print("ranking: " + " > ".join(_label(names, pid) for pid in result.ranking))
    print(
        "net worth: "
        + ", ".join(f"{_label(names, p)}=${result.net_worths[p]}" for p in result.net_worths)
    )
    llm = [a for a in agents if isinstance(a, LLMAgent)]
    if llm:
        print("LLM stats (malformed / illegal / provider-err / fallback / tokens):")
        for a in llm:
            tok = a.usage_totals["prompt_tokens"] + a.usage_totals["completion_tokens"]
            print(
                f"  P{a.seat}({a.name}): "
                f"{a.malformed_replies} / {a.illegal_proposals} / "
                f"{a.provider_errors} / {a.fallbacks} / {tok}"
            )


def _write_artifacts(
    game: Game, result: GameResult, names: list[str], meta: dict, out_dir: str
) -> None:
    out = Path(out_dir)
    slugs = meta.get("slugs")
    tpath = write_transcript(game, result, out / "game.jsonl", seat_models=names, slugs=slugs)
    box = build_box_score(game, result, seat_models=names)
    bpath = write_box_score(box, out / "game.box_score.json")
    print(f"\nwrote transcript: {tpath}")
    print(f"wrote box score:  {bpath}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Snake Eyes — play one game (Step 2).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--models",
        default=None,
        help=f"comma seats from models.toml [players] (default: {','.join(DEFAULT_LINEUP)})",
    )
    parser.add_argument("--bots", choices=("heuristic", "random", "mixed"), default=None)
    parser.add_argument("--mock", action="store_true", help="use the offline mock provider")
    parser.add_argument("--dry-run", action="store_true", help="alias for --mock (no network)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=10000, help="ceiling incl. reasoning")
    parser.add_argument("--max-rounds", type=int, default=80, help="cost/length cap")
    parser.add_argument(
        "--free-parking-pot", action="store_true", help="re-enable the pot (default: off)"
    )
    parser.add_argument(
        "--out", default=None, help="write game.jsonl + game.box_score.json into this directory"
    )
    args = parser.parse_args(argv)

    board = apply_run_house_rules(load_board(), free_parking_pot=args.free_parking_pot)
    agents, meta = _build_agents(args, board)
    names = [a.name for a in agents]

    print(
        f"Playing one game: {meta['mode']}, seed {args.seed}, seats {names} | "
        f"max_rounds={args.max_rounds}, pot={'on' if args.free_parking_pot else 'off'}"
    )
    game = Game(
        board,
        agents,
        seed=args.seed,
        pre_roll_management=False,
        max_rounds=args.max_rounds,
    )
    result = game.run()

    _print_transcript(game, names)
    _print_summary(result, agents, names, meta)
    if args.out:
        _write_artifacts(game, result, names, meta, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
