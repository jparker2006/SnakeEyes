"""Seeded self-play CLI — Step 1 engine validation with no LLMs involved.

Runs N deterministic games with random and/or heuristic bots, prints a per-game
and aggregate summary (winners, rounds, illegal-attempt rates), and verifies that
re-running a seed reproduces a byte-identical game.

    uv run python -m snake_eyes.cli.selfplay --seed 42 --games 100 --bots heuristic
"""

from __future__ import annotations

import argparse
from collections import Counter

from snake_eyes.agents.base import Agent
from snake_eyes.agents.heuristic_bot import HeuristicBot
from snake_eyes.agents.random_bot import RandomBot
from snake_eyes.data.loader import load_board
from snake_eyes.data.static_model import BoardData
from snake_eyes.engine.game import Game


def _make_agents(kind: str, game_seed: int, n: int) -> list[Agent]:
    if kind == "heuristic":
        return [HeuristicBot(f"H{i}") for i in range(n)]
    if kind == "random":
        return [RandomBot(f"R{i}", seed=game_seed * 1000 + i) for i in range(n)]
    if kind == "mixed":
        return [
            HeuristicBot(f"H{i}") if i % 2 == 0 else RandomBot(f"R{i}", seed=game_seed * 1000 + i)
            for i in range(n)
        ]
    raise SystemExit(f"unknown --bots value: {kind!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Snake Eyes seeded self-play (Step 1).")
    parser.add_argument("--seed", type=int, default=0, help="starting seed")
    parser.add_argument("--games", type=int, default=10, help="number of games to run")
    parser.add_argument("--bots", choices=("heuristic", "random", "mixed"), default="heuristic")
    args = parser.parse_args(argv)

    board: BoardData = load_board()
    n = board.meta.players
    seeds = list(range(args.seed, args.seed + args.games))

    win_counts: Counter[int] = Counter()
    backstops = 0
    bankruptcy_finishes = 0
    rounds_total = 0
    illegal = Counter()
    total = Counter()
    first_hash: str | None = None

    print(f"Running {args.games} game(s) with {args.bots} bots, seeds {seeds[0]}..{seeds[-1]}")
    for seed in seeds:
        game = Game(board, _make_agents(args.bots, seed, n), seed=seed)
        res = game.run()
        if first_hash is None:
            first_hash = res.log_hash
        if res.winner_id is not None:
            win_counts[res.winner_id] += 1
        if res.backstopped:
            backstops += 1
        else:
            bankruptcy_finishes += 1
        rounds_total += res.rounds
        for p in game.state.players:
            illegal[p.id] += p.illegal_attempts
            total[p.id] += p.total_attempts

    print("\n--- Results ---")
    print(f"games:                  {args.games}")
    print(f"finished by bankruptcy: {bankruptcy_finishes}")
    print(f"finished by backstop:   {backstops}")
    print(f"avg rounds:             {rounds_total / args.games:.1f}")
    print("wins by seat id:        " + ", ".join(f"P{p}={win_counts.get(p, 0)}" for p in range(n)))
    rates = {p: (illegal[p] / total[p] if total[p] else 0.0) for p in range(n)}
    print("illegal-attempt rate:   " + ", ".join(f"P{p}={rates[p]:.4f}" for p in range(n)))

    # Reproducibility: re-run the first seed and compare the full log hash.
    repeat = Game(board, _make_agents(args.bots, seeds[0], n), seed=seeds[0]).run()
    ok = repeat.log_hash == first_hash
    print(
        f"\nreproducibility (seed {seeds[0]}): {'PASS' if ok else 'FAIL'}  hash={first_hash[:16]}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
