"""Pure board-geometry helpers."""

from __future__ import annotations

from snake_eyes.engine.rules import movement as m


def test_step_forward_no_wrap():
    assert m.step_forward(7, 5) == (12, False)


def test_step_forward_wrap_passes_go():
    assert m.step_forward(38, 5) == (3, True)


def test_step_forward_lands_on_go():
    assert m.step_forward(35, 5) == (0, True)


def test_advance_to_pass_and_no_pass():
    assert m.advance_to(36, 5) is True  # wraps to Reading
    assert m.advance_to(7, 39) is False  # forward to Boardwalk, no wrap
    assert m.advance_to(7, 0) is True  # landing on Go


def test_nearest_railroad_forward():
    rr = (5, 15, 25, 35)
    assert m.nearest_forward(7, rr) == (15, False)
    assert m.nearest_forward(22, rr) == (25, False)
    assert m.nearest_forward(36, rr) == (5, True)  # wraps past Go


def test_nearest_utility_forward():
    ut = (12, 28)
    assert m.nearest_forward(7, ut) == (12, False)
    assert m.nearest_forward(22, ut) == (28, False)
    assert m.nearest_forward(36, ut) == (12, True)


def test_move_relative_back_three():
    assert m.move_relative(7, -3) == 4  # Income Tax
    assert m.move_relative(36, -3) == 33  # Community Chest
    assert m.move_relative(22, -3) == 19
    assert m.move_relative(1, -3) == 38
