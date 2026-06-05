"""Pure board-geometry helpers. No state mutation, no payments.

The orchestrator uses these to decide where a token lands and whether it passed
Go; it then awards salary and resolves the landing itself.
"""

from __future__ import annotations

BOARD_SIZE = 40
GO_INDEX = 0


def step_forward(pos: int, steps: int) -> tuple[int, bool]:
    """Move ``steps`` forward. Returns (new_pos, passed_or_landed_on_go)."""
    raw = pos + steps
    return raw % BOARD_SIZE, raw >= BOARD_SIZE


def advance_to(pos: int, target: int) -> bool:
    """For an absolute forward advance to ``target``: did we pass/land on Go?

    A forward move passes (or lands on) Go exactly when the target index is
    strictly behind the current position — i.e. we wrapped around through 0.
    Landing on Go itself (target 0) is included since 0 < pos for any pos > 0.
    """
    return target < pos


def nearest_forward(pos: int, targets: tuple[int, ...]) -> tuple[int, bool]:
    """Nearest target strictly ahead (wrapping). Returns (target, passed_go)."""
    best = min(targets, key=lambda t: (t - pos) % BOARD_SIZE if t != pos else BOARD_SIZE)
    passed_go = best < pos
    return best, passed_go


def move_relative(pos: int, spaces: int) -> int:
    """Relative move (e.g. go back 3). Backwards moves never collect Go."""
    return (pos + spaces) % BOARD_SIZE
