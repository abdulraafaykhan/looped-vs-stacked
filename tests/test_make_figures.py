"""Tests for `scripts/make_figures.py`, the Task A grokking figure (Requirement 10).

The records are synthetic `metrics.json` files written under pytest's `tmp_path`; they
test the drawing code only and are never committed as results.
"""

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "make_figures.py"
_spec = importlib.util.spec_from_file_location("make_figures", SCRIPT)
make_figures = importlib.util.module_from_spec(_spec)
sys.modules["make_figures"] = make_figures
_spec.loader.exec_module(make_figures)

VARIANTS = ("frac30", "frac50")
MODELS = ("1x1", "1x6")
SEEDS = (0, 1, 2)


def _record(model: str, variant: str, seed: int) -> dict:
    steps = [0, 100, 200, 300, 400]
    train_acc = [0.01, 0.5, 0.995, 1.0, 1.0]
    never_grokked = model == "1x6" and seed == 2
    test_acc = [0.01, 0.02, 0.05, 0.3, 0.4] if never_grokked else [0.01, 0.02, 0.1, 0.6, 0.995]
    return {
        "model": model,
        "variant": variant,
        "seed": seed,
        "data": {"modulus": 113, "train_fraction": 0.3, "n_train": 3831, "n_test": 8938},
        "history": {"step": steps, "train_acc": train_acc, "test_acc": test_acc},
        "grokking": {
            "threshold": 0.99,
            "train_step": 200,
            "test_step": None if never_grokked else 400,
            "delay": None if never_grokked else 200 + 10 * seed,
            "grokked": not never_grokked,
        },
        "chance_accuracy": 1 / 113,
    }


def _write_records(results_dir: Path) -> None:
    for variant in VARIANTS:
        for model in MODELS:
            for seed in SEEDS:
                path = results_dir / "task_a" / model / variant / f"seed_{seed}" / "metrics.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(_record(model, variant, seed)), encoding="utf-8")


def test_one_png_per_variant_at_200_dpi(tmp_path):
    """Requirement 10.1: each variant gives one 12 x 4 inch PNG at 200 dpi."""
    _write_records(tmp_path / "results")
    out_dir = tmp_path / "figures"
    argv = ["--results-dir", str(tmp_path / "results"), "--out-dir", str(out_dir)]
    assert make_figures.main(argv) == 0
    written = sorted(path.name for path in out_dir.iterdir())
    assert written == [f"task_a_grokking_{variant}.png" for variant in VARIANTS]
    for name in written:
        assert plt.imread(out_dir / name).shape == (800, 2400, 4), name


def test_figure_axes_and_never_grokked_label(tmp_path):
    """Requirements 10.2 and 10.3: log step axes, chance line, never-grokked count."""
    _write_records(tmp_path / "results")
    records = [
        r
        for r in make_figures.load_task_a_records(tmp_path / "results")
        if r["variant"] == "frac30"
    ]
    assert len(records) == len(MODELS) * len(SEEDS)
    figure = make_figures.plot_grokking(records, "frac30")
    try:
        train_axis, test_axis, delay_axis = figure.axes
        for axis in (train_axis, test_axis):
            assert axis.get_xscale() == "log"
            assert "chance 1/p" in axis.get_legend_handles_labels()[1]
            assert axis.get_xlabel() == "training step (log scale)"
        # MODEL_GRID lists 1x6 before 1x1, and the delay panel follows that order.
        ticks = [label.get_text() for label in delay_axis.get_xticklabels()]
        assert ticks == ["(1⊗6)\n1 of 3 never grokked", "(1⊗1)"]
    finally:
        plt.close(figure)


def test_no_records_writes_nothing(tmp_path, capsys):
    """Requirement 10.4: no Task A record prints a message, writes nothing, returns 0."""
    out_dir = tmp_path / "figures"
    argv = ["--results-dir", str(tmp_path / "results"), "--out-dir", str(out_dir)]
    assert make_figures.main(argv) == 0
    assert "no Task A metrics.json under" in capsys.readouterr().out
    assert not out_dir.exists()
