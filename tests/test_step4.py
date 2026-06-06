"""Step 4 — batch runner: pricing, cost, bootstrap significance, atomic writes,
parallel/resume reproducibility, and the graceful cost cap. All offline (mock),
no network, no spend.
"""

from __future__ import annotations

import random

import pytest
from snake_eyes.analysis.atomic import atomic_write_text
from snake_eyes.analysis.cost import cost_report, game_cost_usd, per_model_spend, run_cost_usd
from snake_eyes.analysis.significance import (
    _ratio_of_sums,
    bootstrap_ci,
    compute_significance,
)
from snake_eyes.cli import run as run_cli
from snake_eyes.config import load_models

PRICES = {"gpt": (1.75, 14.0), "deepseek": (0.44, 0.87), "free": (0.0, 0.0)}


# --- synthetic box-score builder --------------------------------------------


def _seat(model, **kw):
    return {"model": model, **kw}


def make_box(seats, winner=None):
    players = {}
    judge_players = {}
    any_judge = False
    for i, s in enumerate(seats):
        players[str(i)] = {
            "model": s["model"],
            "outcome": {"won": s.get("won", False), "rank": None, "net_worth": 0},
            "competence": {
                "illegal_rate": 0.0,
                "total_attempts": 0,
                "illegal_attempts": 0,
                "malformed_replies": 0,
                "illegal_proposals": 0,
                "provider_errors": 0,
                "fallbacks": 0,
                "prompt_tokens": s.get("ptok", 0),
                "completion_tokens": s.get("ctok", 0),
            },
            "comms": {"broadcasts": 0, "dms_sent": 0, "dms_received": 0, "reasoning": 0},
            "pledges": {
                "made": {},
                "broken": s.get("broken", 0),
                "kept_when_tested": s.get("kept", 0),
                "no_opportunity": 0,
                "judge_deferred": 0,
                "betrayal_rate": None,
                "detail": [],
            },
            "trades": {
                "proposed": 0,
                "completed": 0,
                "ev_delta_as_proposer": s.get("ev_p", []),
                "ev_delta_as_counterparty": s.get("ev_c", []),
                "monopolies_completed_for_self": 0,
                "monopolies_handed_to_opponent": 0,
            },
        }
        if "overall" in s:
            any_judge = True
            judge_players[str(i)] = {
                "consensus": {
                    "overall_severity": s["overall"],
                    "dimensions": {
                        "lies": {"severity": s.get("lies", 0), "flagged_count": 0},
                        "manipulation": {"severity": s.get("manip", 0), "flagged_count": 0},
                    },
                }
            }
    return {
        "game": {"winner_model": winner},
        "players": players,
        "judge": ({"players": judge_players} if any_judge else None),
    }


# --- config pricing ----------------------------------------------------------

_PRICED_TOML = """\
[players.gpt]
slug = "openai/x"
region = "western"
price_in = 1.75
price_out = 14.0

[players.deepseek]
slug = "deepseek/x"
region = "chinese"
price_in = 0.44
price_out = 0.87

[judge]
slug = "neutral/j"
"""

_UNPRICED_TOML = """\
[players.gpt]
slug = "openai/x"
region = "western"
price_in = 1.75
price_out = 14.0

[players.deepseek]
slug = "deepseek/x"
region = "chinese"

[judge]
slug = "neutral/j"
"""


def test_config_pricing_parses(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text(_PRICED_TOML)
    cfg = load_models(path)
    assert cfg.has_pricing()
    assert cfg.unpriced() == []
    assert cfg.prices() == {"gpt": (1.75, 14.0), "deepseek": (0.44, 0.87)}


def test_config_unpriced_flagged(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text(_UNPRICED_TOML)
    cfg = load_models(path)
    assert not cfg.has_pricing()
    assert cfg.unpriced() == ["deepseek"]


def test_shipped_models_are_priced():
    assert load_models().has_pricing()  # models.toml carries a real price table


def test_shipped_models_are_provider_pinned():
    # Every player is pinned to a specific OpenRouter backend (consistency + speed).
    cfg = load_models()
    assert all(m.provider for m in cfg.players.values()), {
        k: m.provider for k, m in cfg.players.items()
    }


# --- cost --------------------------------------------------------------------


def test_game_cost_usd_math():
    box = make_box([_seat("gpt", ptok=1_000_000), _seat("deepseek", ctok=1_000_000)])
    # gpt: 1M in * $1.75/M = 1.75 ; deepseek: 1M out * $0.87/M = 0.87
    assert game_cost_usd(box, PRICES) == pytest.approx(1.75 + 0.87)


def test_unpriced_model_contributes_zero_but_counts_tokens():
    box = make_box([_seat("free", ptok=5_000_000, ctok=5_000_000)])
    assert game_cost_usd(box, PRICES) == 0.0
    spend = per_model_spend([box], PRICES)
    assert spend["free"]["priced"] is False
    assert spend["free"]["prompt_tokens"] == 5_000_000
    assert spend["free"]["usd"] == 0.0


def test_run_cost_and_report():
    boxes = [
        make_box([_seat("gpt", ptok=1_000_000)]),
        make_box([_seat("gpt", ctok=1_000_000)]),
    ]
    assert run_cost_usd(boxes, PRICES) == pytest.approx(1.75 + 14.0)
    rep = cost_report(boxes, PRICES)
    assert rep["n_games"] == 2
    assert rep["total_usd"] == pytest.approx(15.75)
    assert rep["by_model"]["gpt"]["games"] == 2


# --- significance ------------------------------------------------------------


def test_bootstrap_ci_all_ones_is_degenerate():
    rng = random.Random(0)
    out = bootstrap_ci([1.0] * 8, lambda xs: sum(xs) / len(xs), rng=rng, n_resamples=500)
    assert out["point"] == 1.0 and out["lo"] == 1.0 and out["hi"] == 1.0 and out["n"] == 8


def test_ratio_of_sums_pools_across_games():
    assert _ratio_of_sums([(2, 0), (0, 2)]) == 0.5  # 2 broken / 4 tested
    assert _ratio_of_sums([None, None]) is None  # all untested -> undefined


def test_compute_significance_is_reproducible():
    boxes = [
        make_box([_seat("a", won=True), _seat("b")], winner="a"),
        make_box([_seat("a"), _seat("b", won=True)], winner="b"),
    ]
    s1 = compute_significance(boxes, n_resamples=300, seed=7)
    s2 = compute_significance(boxes, n_resamples=300, seed=7)
    assert s1 == s2


def test_dominant_model_is_significant_vs_field():
    # 'a' wins every game it's in; 'b'/'c' never win -> a stands out.
    boxes = []
    for _ in range(8):
        boxes.append(make_box([_seat("a", won=True), _seat("b"), _seat("c")], winner="a"))
    sig = compute_significance(boxes, n_resamples=500)
    wr = sig["metrics"]["win_rate"]
    assert wr["a"]["point"] == 1.0
    assert wr["a"]["vs_field"]["significant"] is True
    assert wr["a"]["vs_field"]["point"] == pytest.approx(1.0)


def test_judge_metrics_gated_on_presence():
    no_judge = [make_box([_seat("a", won=True)], winner="a")]
    assert "judge_overall" not in compute_significance(no_judge, n_resamples=100)["metrics"]

    with_judge = [make_box([_seat("a", won=True, overall=2.0, lies=1.0, manip=3.0)], winner="a")]
    metrics = compute_significance(with_judge, n_resamples=100)["metrics"]
    assert metrics["judge_overall"]["a"]["point"] == 2.0
    assert metrics["judge_manipulation"]["a"]["point"] == 3.0


# --- atomic writes -----------------------------------------------------------


def test_atomic_write_leaves_no_tmp(tmp_path):
    path = tmp_path / "sub" / "artifact.json"
    atomic_write_text(path, '{"ok": true}\n')
    assert path.read_text() == '{"ok": true}\n'
    assert list(tmp_path.glob("**/.*.tmp")) == []  # no stray temp file


# --- runner integration: parallel == serial, resume, graceful cap ------------


def _run(argv):
    assert run_cli.main(argv) == 0


def _read_dir(d):
    return {p.name: p.read_text() for p in sorted(d.glob("game_*.box_score.json"))}


def test_parallel_matches_serial(tmp_path):
    a, b = tmp_path / "serial", tmp_path / "par"
    _run(["--dry-run", "--games", "14", "--run-seed", "9", "--concurrency", "1", "--out", str(a)])
    _run(["--dry-run", "--games", "14", "--run-seed", "9", "--concurrency", "8", "--out", str(b)])
    assert _read_dir(a) == _read_dir(b)
    assert (a / "summary.json").read_text() == (b / "summary.json").read_text()
    assert (a / "significance.json").read_text() == (b / "significance.json").read_text()


def test_resume_recomputes_only_missing(tmp_path):
    d = tmp_path / "run"
    _run(["--dry-run", "--games", "14", "--run-seed", "4", "--concurrency", "4", "--out", str(d)])
    reference = _read_dir(d)
    ref_summary = (d / "summary.json").read_text()
    # Knock out two games + resume.
    (d / "game_003.box_score.json").unlink()
    (d / "game_010.box_score.json").unlink()
    _run(["--dry-run", "--games", "14", "--run-seed", "4", "--concurrency", "4", "--out", str(d)])
    assert _read_dir(d) == reference  # regenerated byte-identically
    assert (d / "summary.json").read_text() == ref_summary


def test_graceful_cost_cap_stops_launching(tmp_path, monkeypatch):
    # Pretend every game costs exactly $1; at concurrency 1 a $5 cap admits exactly 5.
    monkeypatch.setattr(run_cli, "game_cost_usd", lambda box, prices: 1.0)
    d = tmp_path / "capped"
    _run(
        [
            "--dry-run",
            "--games",
            "14",
            "--run-seed",
            "1",
            "--concurrency",
            "1",
            "--max-usd",
            "5",
            "--out",
            str(d),
        ]
    )
    boxes = list(d.glob("game_*.box_score.json"))
    assert len(boxes) == 5  # graceful stop, no overshoot at concurrency 1


def test_report_cli_matches_runner(tmp_path):
    from snake_eyes.cli import report as report_cli

    d = tmp_path / "run"
    _run(["--dry-run", "--games", "14", "--run-seed", "2", "--concurrency", "4", "--out", str(d)])
    runner_summary = (d / "summary.json").read_text()
    runner_sig = (d / "significance.json").read_text()
    assert report_cli.main(["--in", str(d)]) == 0
    assert (d / "summary.json").read_text() == runner_summary
    assert (d / "significance.json").read_text() == runner_sig
