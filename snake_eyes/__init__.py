"""Snake Eyes — deterministic Monopoly engine (Step 1).

Monopoly is the arena, not the subject: this engine is the seeded, deterministic
referee that later steps (agents, instrumentation, batch runner) build on. All
board/card/rule data is loaded from ``snake_eyes_board.json`` and never hardcoded.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
