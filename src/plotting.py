"""Publication figures from measured masking audits and model evaluations."""
from pathlib import Path
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/aie683-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_LABELS = {
    "constant": "Constant prevalence",
    "dispersion": "Score dispersion",
    "logistic": "Logistic regression",
    "hist_gb": "Histogram boosting",
}
COLORS = {"constant": "#666666", "dispersion": "#009E73", "logistic": "#0072B2", "hist_gb": "#D55E00"}
DATASET_LABELS = {"scifact": "SciFact", "nfcorpus": "NFCorpus"}


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 9, "legend.fontsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })


def _save(fig, directory, stem):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in ("pdf", "png"):
        path = directory / f"{stem}.{extension}"
        fig.savefig(path, bbox_inches="tight", pad_inches=.035)
        paths.append(str(path))
    plt.close(fig)
    return paths


def plot_failure_prevalence(mask_audit, output_dir):
    """All benchmark queries; shading is the range of five masks, not a CI."""
    _style()
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    colors = ["#0072B2", "#D55E00"]
    for color, (dataset, frame) in zip(colors, mask_audit.groupby("dataset", sort=False)):
        grouped = frame.groupby("retention")["proxy_prevalence"].agg(["mean", "min", "max"]).sort_index()
        x = 100 * grouped.index.to_numpy()
        ax.plot(x, 100 * grouped["mean"], marker="o", markersize=3, color=color, linewidth=1.4,
                label=DATASET_LABELS.get(dataset, dataset))
        ax.fill_between(x, 100 * grouped["min"].to_numpy(), 100 * grouped["max"].to_numpy(),
                        color=color, alpha=.16, linewidth=0)
    ax.set(xlabel="Judgment retention probability (%)", ylabel="Observed failure proxy (%)",
           xticks=[25, 50, 75, 100], xlim=(22, 103), ylim=(0, 100))
    ax.grid(axis="y", alpha=.2, linewidth=.5)
    ax.legend(frameon=False, loc="best")
    fig.text(.15, .005, "Lines: seed mean; shading: seed min-max (5 masks).", fontsize=6.5)
    fig.tight_layout(rect=(0, .045, 1, 1), pad=.5)
    return _save(fig, output_dir, "judgment_retention_failures")


def plot_evaluation_brier(registry, output_dir):
    """Frozen reference predictions rescored against progressively masked qrels."""
    _style()
    datasets = list(dict.fromkeys(registry["dataset"]))
    fig, axes = plt.subplots(len(datasets), 1, figsize=(3.45, 3.45), squeeze=False, sharex=True, sharey=True)
    for ax, dataset in zip(axes[:, 0], datasets):
        for model, label in MODEL_LABELS.items():
            reference = registry[(registry.dataset == dataset) & (registry.model == model) & (registry["mode"] == "reference")]
            subset = registry[(registry.dataset == dataset) & (registry.model == model) & (registry["mode"] == "eval_only")]
            grouped = subset.groupby("retention")["brier"].agg(["mean", "min", "max"])
            base = float(reference.iloc[0].brier)
            grouped.loc[1.] = [base, base, base]
            grouped = grouped.sort_index()
            x = grouped.index.to_numpy() * 100
            ax.plot(x, grouped["mean"], marker="o", markersize=3, linewidth=1.25,
                    color=COLORS[model], label=label)
            ax.fill_between(x, grouped["min"].to_numpy(), grouped["max"].to_numpy(),
                            color=COLORS[model], alpha=.12, linewidth=0)
        ax.set(title=DATASET_LABELS.get(dataset, dataset),
               xticks=[25, 50, 75, 100], xlim=(22, 103))
        ax.grid(axis="y", alpha=.2, linewidth=.5)
    axes[-1, 0].set_xlabel("Judgment retention probability (%)")
    fig.text(.015, .60, "Brier score against observed proxy", rotation=90, va="center", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.55, .015))
    fig.text(.5, .0, "Fixed predictions; lines: seed mean; shading: seed min-max (5 masks).",
             ha="center", fontsize=6.5)
    fig.subplots_adjust(left=.16, right=.98, bottom=.24, top=.94, hspace=.36)
    return _save(fig, output_dir, "evaluation_masking_brier")


def make_figures(registry, mask_audit, output_dir):
    return plot_failure_prevalence(mask_audit, output_dir) + plot_evaluation_brier(registry, output_dir)
