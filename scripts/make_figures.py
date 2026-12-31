"""Draw the Task A grokking figures from the run records in `results/`.

The script reads every `results/task_a/<model>/<variant>/seed_<n>/metrics.json` written by
`scripts/run_experiment.py` and saves one PNG per variant: train accuracy and test accuracy
against training step, and the grokking delay of each seed. Figures are only ever drawn
from the committed records, never edited by hand. See docs/METHODS.md sections 14 to 16.

Run from the repository root:

    uv run python scripts/make_figures.py --results-dir results --out-dir docs/figures
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

# Agg draws to files only, so the script also runs on machines without a display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from looped_vs_stacked.metrics import GROK_THRESHOLD  # noqa: E402
from looped_vs_stacked.models import MODEL_GRID  # noqa: E402
from looped_vs_stacked.stats import mean_t_interval  # noqa: E402

# Okabe-Ito palette: colours that stay distinct under the common forms of colour blindness.
OKABE_ITO = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#000000",
)
MODEL_COLOURS = dict(zip(MODEL_GRID, OKABE_ITO, strict=False))
MODEL_ORDER = list(MODEL_GRID)
DPI = 200


def load_task_a_records(results_dir: Path) -> list[dict]:
    """Read every Task A run record under `results_dir`.

    Args:
        results_dir: The results root, usually `results`.

    Returns:
        The parsed `metrics.json` dicts, sorted by model in `MODEL_GRID` order, then
        variant, then seed.
    """
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in results_dir.glob("task_a/*/*/seed_*/metrics.json")
    ]
    return sorted(records, key=lambda r: (MODEL_ORDER.index(r["model"]), r["variant"], r["seed"]))


def _plot_accuracy(axis: Axes, records: list[dict], key: str, title: str) -> None:
    """Draw one accuracy history per seed, coloured by model, with the chance level."""
    labelled: set[str] = set()
    for record in records:
        history = record["history"]
        # Step 0 cannot sit on a log axis; it is the untrained starting point.
        points = [
            (step, acc) for step, acc in zip(history["step"], history[key], strict=True) if step
        ]
        if not points:
            continue
        steps, accuracies = zip(*points, strict=True)
        model = record["model"]
        axis.plot(
            steps,
            accuracies,
            color=MODEL_COLOURS[model],
            alpha=0.7,
            label=None if model in labelled else f"({model.replace('x', '⊗')})",
        )
        labelled.add(model)
    axis.axhline(records[0]["chance_accuracy"], color="grey", linestyle="--", label="chance 1/p")
    axis.set_xscale("log")
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("training step (log scale)")
    axis.set_ylabel(f"{title} (fraction correct)")
    axis.set_title(title)
    axis.legend(loc="upper left", fontsize="small")


def _plot_delays(axis: Axes, records: list[dict]) -> None:
    """Draw each seed's grokking delay per model, with the mean and its 95% t-interval."""
    by_model: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_model[record["model"]].append(record)
    models = [model for model in MODEL_ORDER if model in by_model]
    tick_labels = []
    for position, model in enumerate(models):
        delays = [r["grokking"]["delay"] for r in by_model[model] if r["grokking"]["grokked"]]
        never = len(by_model[model]) - len(delays)
        axis.scatter(
            [position] * len(delays), delays, color=MODEL_COLOURS[model], alpha=0.7, zorder=3
        )
        if len(delays) >= 2:
            interval = mean_t_interval(delays)
            axis.errorbar(
                position + 0.15,
                interval.mean,
                yerr=[[interval.mean - interval.low], [interval.high - interval.mean]],
                fmt="o",
                color="black",
                capsize=4,
            )
        label = f"({model.replace('x', '⊗')})"
        if never:
            label += f"\n{never} of {len(by_model[model])} never grokked"
        tick_labels.append(label)
    axis.set_xticks(range(len(models)), tick_labels)
    axis.set_xlim(-0.5, len(models) - 0.5)
    axis.set_ylabel("grokking delay (training steps)")
    axis.set_title(f"delay: test step - train step at {GROK_THRESHOLD:.0%}")


def plot_grokking(records: list[dict], variant: str) -> Figure:
    """Draw the grokking figure of one variant.

    Panels: train accuracy and test accuracy against training step on a log axis (one
    line per seed, one colour per model, chance `1/p` dashed), and the grokking delay
    `test step − train step` of each seed, with the mean and 95% t-interval when at
    least 2 seeds grokked. See docs/METHODS.md sections 14 and 15.

    Args:
        records: Run records of this variant, as returned by `load_task_a_records`.
        variant: The variant name shown in the title.

    Returns:
        A 12 by 4 inch figure with three axes.
    """
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    _plot_accuracy(axes[0], records, "train_acc", "train accuracy")
    _plot_accuracy(axes[1], records, "test_acc", "test accuracy")
    _plot_delays(axes[2], records)
    data = records[0]["data"]
    figure.suptitle(
        f"Task A, modular addition p = {data['modulus']}, "
        f"train fraction {data['train_fraction']}, variant {variant}"
    )
    return figure


def main(argv: list[str] | None = None) -> int:
    """Write one grokking PNG per Task A variant found under the results directory.

    Args:
        argv: Command-line arguments without the program name; `None` reads `sys.argv`.

    Returns:
        0, also when no record exists (then nothing is written).
    """
    parser = argparse.ArgumentParser(description="Draw Task A figures from results/.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args(argv)

    records = load_task_a_records(args.results_dir)
    if not records:
        print(f"no Task A metrics.json under {args.results_dir / 'task_a'}")
        return 0
    by_variant: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_variant[record["variant"]].append(record)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for variant, variant_records in sorted(by_variant.items()):
        figure = plot_grokking(variant_records, variant)
        path = args.out_dir / f"task_a_grokking_{variant}.png"
        figure.savefig(path, dpi=DPI)
        plt.close(figure)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
