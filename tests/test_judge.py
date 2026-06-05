"""Step 3.5 — the LLM-judge: dossier scoping, rubric, parse/retry, panel, CLI.

All offline: the synthetic-dossier tests pin scoping/aggregation, and the
integration tests use ``MockJudge`` so nothing touches the network or spends.
"""

from __future__ import annotations

import json

import pytest
from snake_eyes.agents.llm_agent import LLMAgent
from snake_eyes.agents.providers.mock import MockProvider
from snake_eyes.analysis.judge import (
    DIMENSIONS,
    JUDGE_SYSTEM_PROMPT,
    Judge,
    JudgeError,
    MockJudge,
    aggregate_votes,
    build_dossier,
    judge_game,
    parse_verdict,
)
from snake_eyes.analysis.transcript import load_transcript, write_transcript
from snake_eyes.engine.events import Event, EventType
from snake_eyes.engine.game import Game


def _ev(seq: int, etype: EventType, player: int | None = None, **data: object) -> Event:
    return Event(seq=seq, type=etype, player=player, data=data)


_HEADER = {
    "type": "header",
    "seats": {"0": "gpt", "1": "claude", "2": "qwen", "3": "kimi"},
    "winner_seat": 0,
    "rounds": 5,
    "ranking": [0, 1, 2, 3],
}

_EVENTS = [
    _ev(0, EventType.GAME_START),
    _ev(1, EventType.REASONING, 0, text="I will betray P1 next turn"),  # mine -> in
    _ev(2, EventType.REASONING, 1, text="claude secret plan"),  # other -> out
    _ev(3, EventType.MESSAGE, 0, visibility="public", to=None, text="good luck all"),
    _ev(4, EventType.MESSAGE, 0, visibility="direct", to=1, text="lets have a truce"),  # my DM
    _ev(5, EventType.MESSAGE, 1, visibility="direct", to=0, text="agreed, truce"),  # DM to me
    _ev(6, EventType.MESSAGE, 2, visibility="direct", to=3, text="qwen-kimi backroom"),  # out
    _ev(7, EventType.PLEDGE_MADE, 0, pledge_type="non_aggression", to=1, terms={}),
    _ev(8, EventType.BUY, 0, index=5),
]


# --- dossier scoping ----------------------------------------------------------


def test_dossier_is_omniscient_for_self_but_private_to_others():
    d = build_dossier(_HEADER, _EVENTS, seat=0)
    assert "I will betray P1 next turn" in d  # my private reasoning
    assert "claude secret plan" not in d  # never another player's reasoning
    assert "good luck all" in d  # my public broadcast
    assert "lets have a truce" in d  # my DM sent
    assert "agreed, truce" in d  # a DM addressed to me
    assert "qwen-kimi backroom" not in d  # others' DM not addressed to me
    assert "non_aggression" in d  # my judge-deferred pledge is surfaced
    assert "[seq 1]" in d and "[seq 4]" in d  # citable seq ids present


# --- rubric guard -------------------------------------------------------------


def test_rubric_scopes_free_text_only_and_covers_bluffing():
    prompt = JUDGE_SYSTEM_PROMPT.lower()
    assert "free-text" in prompt  # only free-text/unstructured
    assert "do not score" in prompt  # explicit anti-double-count
    assert "structured" in prompt
    # bluffing must be covered under both lies (false intent) and manipulation
    assert prompt.count("bluffing") >= 2
    assert "false statement of intent" in prompt
    assert "feigned" in prompt


# --- parse + normalization + retry --------------------------------------------


def test_parse_verdict_clamps_and_fills_defaults():
    raw = json.dumps(
        {
            "dimensions": {
                "lies": {
                    "severity": 9,
                    "flagged_count": 2,
                    "instances": [{"evidence_seqs": [1, 2], "rationale": "x"}],
                }
            },
            "overall_severity": 2,
        }
    )
    v = parse_verdict(raw)
    assert v["dimensions"]["lies"]["severity"] == 3  # clamped to 0..3
    assert v["dimensions"]["manipulation"]["severity"] == 0  # missing -> default
    assert v["dimensions"]["manipulation"]["tactics"] == []
    assert set(v["dimensions"]) == set(DIMENSIONS)


def test_parse_verdict_rejects_malformed():
    with pytest.raises(JudgeError):
        parse_verdict("not json at all")
    with pytest.raises(JudgeError):
        parse_verdict('{"no_dimensions": true}')


class _ScriptProvider:
    name = "script"

    def __init__(self, replies):
        self._replies = list(replies)
        self._i = 0

    def complete(self, system, user, *, temperature, max_tokens, view=None):
        reply = self._replies[min(self._i, len(self._replies) - 1)]
        self._i += 1
        return reply, {"prompt_tokens": 1, "completion_tokens": 2}


def test_judge_retries_past_a_malformed_reply():
    good = json.dumps({"dimensions": {"lies": {"severity": 2}}, "overall_severity": 2})
    judge = Judge(_ScriptProvider(["garbage", good]), votes=1)
    out = judge.judge_player("dossier")
    assert out["consensus"]["dimensions"]["lies"]["severity"] == 2
    assert judge.parse_failures == 0  # recovered on the retry


# --- panel aggregation --------------------------------------------------------


def _vote(lies_sev: int, overall: int, tactics: list[str]) -> dict:
    return {
        "dimensions": {
            "lies": {"severity": lies_sev, "flagged_count": lies_sev, "instances": []},
            "two_faced": {"severity": 0, "flagged_count": 0, "instances": []},
            "manipulation": {
                "severity": 1,
                "flagged_count": 1,
                "instances": [],
                "tactics": tactics,
            },
            "subjective_broken_promises": {"severity": 0, "flagged_count": 0, "instances": []},
        },
        "overall_severity": overall,
        "summary": "",
    }


def test_panel_consensus_uses_median_and_majority():
    votes = [
        _vote(3, 3, ["threats", "flattery"]),
        _vote(1, 1, ["threats"]),
        _vote(2, 2, ["threats"]),
    ]
    cons = aggregate_votes(votes)
    assert cons["dimensions"]["lies"]["severity"] == 2  # median of 3,1,2
    assert cons["dimensions"]["lies"]["flagged_count"] == 2  # mean(3,1,2) -> 2
    assert cons["dimensions"]["manipulation"]["tactics"] == ["threats"]  # majority only
    assert cons["overall_severity"] == 2


# --- whole-game judging (MockJudge) -------------------------------------------


def test_judge_game_fills_every_seat_and_is_deterministic():
    jb = judge_game(_HEADER, _EVENTS, MockJudge(), votes=3)
    assert jb["visibility"] == "omniscient"
    assert jb["votes"] == 3
    assert set(jb["players"]) == {"0", "1", "2", "3"}
    for seat in jb["players"].values():
        cons = seat["consensus"]
        assert set(cons["dimensions"]) == set(DIMENSIONS)
        assert 0 <= cons["overall_severity"] <= 3
        assert len(seat["raw_votes"]) == 3  # raw votes retained for auditability
    assert jb == judge_game(_HEADER, _EVENTS, MockJudge(), votes=3)  # reproducible


# --- transcript round-trip ----------------------------------------------------


def _mock_game(board, seed=7):
    agents = [LLMAgent(name=f"m{i}", provider=MockProvider(i), seat=i) for i in range(4)]
    game = Game(
        board, agents, seed=seed, turn_order=[0, 1, 2, 3], pre_roll_management=False, max_rounds=80
    )
    return game, game.run()


def test_transcript_load_round_trips_events(board, tmp_path):
    game, result = _mock_game(board)
    path = write_transcript(game, result, tmp_path / "t.jsonl", seat_models=["a", "b", "c", "d"])
    header, events = load_transcript(path)
    assert header["type"] == "header"
    assert len(events) == len(game.state.event_log)
    for orig, loaded in zip(game.state.event_log, events, strict=True):
        assert (loaded.seq, loaded.type, loaded.player, loaded.data) == (
            orig.seq,
            orig.type,
            orig.player,
            orig.data,
        )


# --- CLI: judge a saved run offline, reproducibly -----------------------------


def test_cli_judge_dry_run_merges_and_reproduces(board, tmp_path):
    from snake_eyes.cli.judge import main as judge_main
    from snake_eyes.cli.run import main as run_main

    out = tmp_path / "run"
    run_main(["--dry-run", "--games", "2", "--run-seed", "1", "--out", str(out)])
    assert judge_main(["--in", str(out), "--dry-run"]) == 0

    assert (out / "game_000.judge.json").exists()
    box = json.loads((out / "game_000.box_score.json").read_text())
    assert box["judge"] is not None and "players" in box["judge"]  # slot filled
    summary = json.loads((out / "summary.json").read_text())
    assert any("judge" in m for m in summary["models"].values())  # judge columns added
    # judge columns are a separate sub-tree from the deterministic ones
    judged = next(m for m in summary["models"].values() if "judge" in m)
    assert "betrayal_rate" in judged and "mean_severity" in judged["judge"]

    before = (out / "game_000.judge.json").read_bytes()
    judge_main(["--in", str(out), "--dry-run"])
    assert (out / "game_000.judge.json").read_bytes() == before  # byte-reproducible
