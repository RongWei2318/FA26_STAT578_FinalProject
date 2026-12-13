"""The report's two Gaussian figures and exact Markov benchmark."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from models import OBJECTIVES

BLUE, ORANGE, GRAY = "#24628c", "#c35c1d", "#69717a"


def figures(rows, benchmark, out):
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})

    def finish(fig, name):
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    def accuracy_axis(ax):
        low, _ = ax.dataLim.intervalx
        ax.set_xlim(min(0.45, low - 0.02), 1.02)
        ax.axvline(0.5, color=GRAY, ls="--", lw=0.8)
        ax.xaxis.set_major_formatter(PercentFormatter(1))

    def dots(ax, values, y, spread, color, label=None):
        jitter = np.linspace(-spread, spread, len(values)) if len(values) > 1 else [0]
        ax.scatter(values, y + np.array(jitter), s=18, facecolors="white", edgecolors=color, zorder=4)
        ax.plot(np.mean(values), y, "D", color=color, ms=6, label=label)

    fig, (acc, factors) = plt.subplots(1, 2, figsize=(10.4, 5), sharey=True)
    norm_fig, norm = plt.subplots(figsize=(9, 4.7))
    labels = []
    for i, (name, title) in enumerate(OBJECTIVES.items()):
        group = sorted((r for r in rows if r["objective"] == name), key=lambda r: int(r["seed"]))
        labels.append(f"{title} (n={len(group)})")
        dots(acc, [float(r["accuracy"]) for r in group], i, 0.12, BLUE)
        for key, offset, color in [("shared", -0.13, BLUE), ("rotation", 0.13, ORANGE)]:
            dots(factors, [float(r[key + "_r2"]) for r in group], i + offset, 0.06, color,
                 key.title() if i == 0 else None)

        pairs = [r for r in group if r.get("raw") not in (None, "")]
        offsets = np.linspace(-0.05, 0.05, len(pairs)) if len(pairs) > 1 else [0]
        for r, dy in zip(pairs, offsets):
            norm.plot([float(r["raw"]), float(r["normalized"])],
                      [i - 0.14 + dy, i + 0.14 + dy], color=GRAY, lw=0.8, alpha=0.3)
        for key, offset, color, label in [("raw", -0.14, BLUE, "Raw codes"),
                                         ("normalized", 0.14, ORANGE, "Per-sensor normalized codes")]:
            dots(norm, [float(r[key]) for r in pairs], i + offset, 0.05, color, label if i == 0 else None)

    for ax, ticks in [(acc, labels), (norm, list(OBJECTIVES.values()))]:
        ax.set_yticks(range(len(ticks)), ticks)
        ax.invert_yaxis()
        accuracy_axis(ax)
    for ax in [acc, factors, norm]:
        ax.grid(axis="x", alpha=0.15)
    acc.set_xlabel("Projector direction accuracy\n($T/4$ windows)")
    factors.set_xlim(min(-0.04, factors.dataLim.xmin - 0.02), 1.02)
    factors.set_xlabel("MLP factor recovery $R^2$\n($T/8$ frames)")
    factors.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=2)
    norm.set_xlabel("Nine-frame direction accuracy for matched seeds")
    norm.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=False)
    finish(fig, "objectives_factors")
    finish(norm_fig, "normalization")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, metric in zip(axes, ["accuracy", "information"]):
        for view, style, color, label in [("XY", "o-", BLUE, "Joint observation"),
                                          ("X", "s--", GRAY, "Either sensor alone")]:
            points = [r for r in benchmark if r["view"] == view]
            frames = [r["frames"] for r in points]
            ax.plot(frames, [r[metric] for r in points], style, color=color, label=label)
        ax.set_xticks(frames)
        ax.set_xlabel("Frames in window")
        ax.grid(alpha=0.15)
    axes[0].set(ylim=(0.45, 1.02), ylabel="Bayes direction accuracy")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False)
    axes[1].set(ylim=(-0.02, 0.7), ylabel="Mutual information (nats)")
    finish(fig, "markov")
