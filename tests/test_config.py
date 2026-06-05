"""Model-pool config (8 per-model tables + judge) and .env loading."""

from __future__ import annotations

import os

import pytest
from snake_eyes.config import load_dotenv, load_models

_GOOD = """\
[players.gpt]
slug = "openai/gpt-x-2026-01-01"
lab = "OpenAI"
region = "western"
tier = "standard"
capability_index = 60
capability_source = "AA"

[players.qwen]
slug = "qwen/qwen-x-2026-01-01"
lab = "Alibaba"
region = "chinese"
tier = "standard"

[judge]
slug = "neutral/judge-x-2026-01-01"
"""

_JUDGE_IS_PLAYER = """\
[players.gpt]
slug = "openai/gpt-x"
region = "western"

[judge]
slug = "openai/gpt-x"
"""

_BAD_REGION = """\
[players.gpt]
slug = "openai/gpt-x"
region = "martian"

[judge]
slug = "neutral/judge-x"
"""


def _write(tmp_path, text):
    path = tmp_path / "models.toml"
    path.write_text(text)
    return path


def test_load_models_ok(tmp_path):
    cfg = load_models(_write(tmp_path, _GOOD))
    assert cfg.pool == ["gpt", "qwen"]  # insertion order preserved
    assert cfg.players["gpt"].slug == "openai/gpt-x-2026-01-01"
    assert cfg.players["gpt"].region == "western"
    assert cfg.players["gpt"].capability_index == 60.0
    assert cfg.players["qwen"].region == "chinese"
    assert cfg.judge == "neutral/judge-x-2026-01-01"
    assert not cfg.has_placeholders()


def test_judge_must_not_be_a_player(tmp_path):
    with pytest.raises(ValueError, match="judge"):
        load_models(_write(tmp_path, _JUDGE_IS_PLAYER))


def test_region_is_validated(tmp_path):
    with pytest.raises(ValueError, match="region"):
        load_models(_write(tmp_path, _BAD_REGION))


def test_shipped_pool_is_eight_pinned_with_neutral_judge():
    cfg = load_models()  # the real snake_eyes/config/models.toml
    assert len(cfg.pool) == 8
    assert "mimo" in cfg.pool and "minimax" not in cfg.pool  # 8th model is Xiaomi MiMo
    assert not cfg.has_placeholders()  # pinned for live runs
    assert cfg.judge not in cfg.slugs().values()  # judge is not a player
    assert {m.region for m in cfg.players.values()} == {"western", "chinese"}
    # Every player carries a real capability score + dated source.
    for m in cfg.players.values():
        assert m.capability_index > 0
        assert m.capability_date == "2026-06-04"
        assert "v4.0" in m.capability_source


def test_load_dotenv_populates_environ(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nOPENROUTER_API_KEY="sk-or-test"\n\nFOO=bar\n')
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    load_dotenv(env)
    assert os.environ["OPENROUTER_API_KEY"] == "sk-or-test"
    assert os.environ["FOO"] == "bar"
