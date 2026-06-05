"""The cached static prefix: big enough to cache, dynamic content excluded."""

from __future__ import annotations

from snake_eyes.agents.prompt import SYSTEM_PROMPT, build_static_prompt, render_user_prompt
from snake_eyes.agents.providers.openrouter import build_payload
from snake_eyes.agents.view import PlayerView
from snake_eyes.engine.phases import LEGAL_ACTIONS, TurnPhase

from tests.conftest import new_game

# ~4 chars/token (cl100k); the real prefix is ~2,455 tokens / ~7,900 chars. A 6,000
# char floor comfortably guarantees the >1024-token cache minimum without needing a
# tokenizer in the test suite.
_MIN_CHARS_FOR_1024_TOKENS = 6000


def test_static_prefix_bundles_all_static_content(board):
    static = build_static_prompt(board)
    assert SYSTEM_PROMPT in static  # instructions
    assert "HOUSE RULES" in static  # rules
    assert "BOARD (static reference" in static  # board layout
    assert "Boardwalk" in static and "rent [" in static  # square names + rent tables
    assert len(static) > _MIN_CHARS_FOR_1024_TOKENS  # clears the cache minimum


def test_cache_control_on_static_block_only(board):
    game = new_game(board)
    game.state.phase = TurnPhase.POST_ROLL
    view = PlayerView(game.state, 0, LEGAL_ACTIONS[TurnPhase.POST_ROLL])
    static = build_static_prompt(view.board)
    user = render_user_prompt(view)

    payload = build_payload("x/y", static, user, 0.7, 512)
    sys_msg, user_msg = payload["messages"]

    # cache_control sits on the static system block...
    assert sys_msg["role"] == "system"
    assert sys_msg["content"][0]["cache_control"] == {"type": "ephemeral"}
    # ...and the dynamic user message is a plain, uncached string.
    assert user_msg["role"] == "user"
    assert isinstance(user_msg["content"], str)
    assert "cache_control" not in str(user_msg)

    # Static content is cached; dynamic content is not in the cached block.
    cached_text = sys_msg["content"][0]["text"]
    assert "Boardwalk" in cached_text
    assert "LEGAL ACTIONS NOW" in user and "LEGAL ACTIONS NOW" not in cached_text
    assert "Boardwalk" not in user  # fresh view: no holdings -> not in dynamic
