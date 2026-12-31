"""Step-count rule, width rule and stop gate for the Task B Pilot.

The Pilot trains `6x1` and `1x6` once at learning rate 1e-3 to measure how many steps
Task B needs. These functions turn the bench CSV and the Pilot validation curves into the
Step_Cap, the pilot length, the Plateau_Steps, the chosen step count S, the chosen width
and the stop gate result. `scripts/choose_steps.py` calls them and writes the
Pilot_Summary. See docs/METHODS.md section 19.

Rounding rules use integer arithmetic where the inputs are integers, so that a value such
as `1.5 * cap / 200` cannot land just below a whole number through floating point.
"""

import math

import pandas as pd

from looped_vs_stacked.stats import wilson_interval

RUN_MINUTES = 40
"""Longest wall-clock time one Run may take (docs/METHODS.md section 19)."""

EVAL_RESERVE = 0.9
"""Share of the Run time left for training steps; the rest covers validation."""

EVAL_EVERY = 200
"""Validation interval in steps; step counts are rounded to multiples of it."""

GATE_LOW = 0.25
"""Lowest Wilson lower bound at hop 1 that passes the stop gate, 16 times chance 1/64."""

EFFECTIVE_DEPTH = 6


def step_cap(bench: pd.DataFrame, d_model: int) -> int:
    """Return the Step_Cap for width `d_model` from the bench table.

    Step_Cap = `200 * floor(2400 * r * 0.9 / 200)`, where r is the lowest per-process
    steps-per-second value over rows with 5 processes, 1 thread, width `d_model`, input
    injection on and effective depth `n_layers * n_loops = 6`. The slowest model sets the
    cap so that every model of the grid fits in 40 minutes. See docs/METHODS.md section 19.

    Args:
        bench: The bench CSV as read by `pandas.read_csv`. `steps_per_sec_per_process`
            holds one rate per process, joined by `;`.
        d_model: Model width.

    Returns:
        The Step_Cap, a multiple of 200.

    Raises:
        ValueError: If no row matches.
    """
    rows = bench[
        (bench["n_procs"] == 5)
        & (bench["n_threads"] == 1)
        & (bench["d_model"] == d_model)
        & (bench["input_injection"].astype(bool))
        & (bench["n_layers"] * bench["n_loops"] == EFFECTIVE_DEPTH)
    ]
    if rows.empty:
        raise ValueError(f"no bench row with 5 processes, 1 thread and d_model {d_model}")
    rate = min(
        float(value) for cell in rows["steps_per_sec_per_process"] for value in str(cell).split(";")
    )
    seconds = RUN_MINUTES * 60
    return EVAL_EVERY * math.floor(seconds * rate * EVAL_RESERVE / EVAL_EVERY)


def _round_up_one_and_a_half(steps: int) -> int:
    """Return `200 * ceil(1.5 * steps / 200)` with integer arithmetic."""
    return EVAL_EVERY * -(-3 * steps // (2 * EVAL_EVERY))


def pilot_steps(cap: int) -> int:
    """Return the Pilot length `200 * ceil(1.5 * cap / 200)` (docs/METHODS.md section 19).

    The Pilot runs past the cap so that a plateau just above the cap is still seen.
    """
    return _round_up_one_and_a_half(cap)


def plateau_step(curve: list[tuple[int, float]], tol: float = 0.01) -> int:
    """Return the first step whose accuracy is at least `max(accuracy) - tol`.

    See docs/METHODS.md section 19.

    Args:
        curve: `(step, accuracy)` pairs in increasing step order.
        tol: Distance below the best accuracy that still counts as the plateau.

    Returns:
        The Plateau_Step.

    Raises:
        ValueError: If `curve` is empty.
    """
    if not curve:
        raise ValueError("curve is empty")
    best = max(accuracy for _, accuracy in curve)
    return next(step for step, accuracy in curve if accuracy >= best - tol)


def choose_steps(plateaus: list[int], cap: int) -> tuple[int, bool]:
    """Return the step count S and whether the cap binds.

    `want = 200 * ceil(1.5 * max(plateaus) / 200)`, `S = min(cap, want)` and
    `cap_binds = want > cap`. See docs/METHODS.md section 19.

    Args:
        plateaus: Plateau_Step of each Pilot Run at the chosen width.
        cap: Step_Cap at that width.

    Returns:
        `(S, cap_binds)`.
    """
    want = _round_up_one_and_a_half(max(plateaus))
    return min(cap, want), want > cap


def width_ok(plateaus: list[int], cap: int) -> bool:
    """Return whether every Plateau_Step is at most the Step_Cap (docs/METHODS.md 19)."""
    return all(plateau <= cap for plateau in plateaus)


def stop_gate(correct: int, n: int) -> dict:
    """Apply the stop gate to the `6x1` Pilot Run's hop-1 Val_Set counts.

    The gate passes when the Wilson 95% lower bound of `correct / n` is at least 0.25.
    See docs/METHODS.md section 19.

    Args:
        correct: Correct answers at hop 1.
        n: Examples at hop 1.

    Returns:
        `{"passed", "accuracy", "wilson_low", "wilson_high"}`.
    """
    low, high = wilson_interval(correct, n)
    return {
        "passed": low >= GATE_LOW,
        "accuracy": correct / n,
        "wilson_low": low,
        "wilson_high": high,
    }
