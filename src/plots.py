"""Create the figures used in the README from data/ and results/metrics.json.

Usage:
    python src/plots.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import LABELS, load_split

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
NAMES = {"rnn": "SimpleRNN", "lstm": "LSTM", "bilstm": "BiLSTM"}
COLORS = {"rnn": "#9aa5b1", "lstm": "#2f6fdd", "bilstm": "#e07a1f"}
CLASS_COLORS = ["#d64545", "#9aa5b1", "#2e9e5b"]  # negative, neutral, positive

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})


def label_distribution():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, split in zip(axes, ["train", "valid", "test"]):
        counts = load_split(split)["label"].value_counts().reindex(LABELS)
        bars = ax.bar(LABELS, counts.values, color=CLASS_COLORS)
        ax.bar_label(bars, labels=[f"{v}\n({v / counts.sum():.0%})" for v in counts.values], fontsize=8)
        ax.set_title(f"{split} (n={counts.sum():,})")
        ax.set_ylim(0, counts.max() * 1.3)
    fig.suptitle("Label distribution per split")
    fig.tight_layout()
    fig.savefig(FIG / "label_distribution.png")
    plt.close(fig)


def length_distribution():
    fig, ax = plt.subplots(figsize=(7, 3.4))
    lengths = load_split("train")["text"].str.split().str.len()
    ax.hist(lengths, bins=40, color="#2f6fdd", alpha=0.85)
    ax.axvline(lengths.median(), color="black", ls="--", lw=1, label=f"median = {int(lengths.median())} tokens")
    ax.set_xlabel("tokens per review")
    ax.set_ylabel("reviews")
    ax.set_title("Review length (training set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "length_distribution.png")
    plt.close(fig)


def training_curves(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for r in results:
        h, c, name = r["history"], COLORS[r["model"]], NAMES[r["model"]]
        axes[0].plot(h["epoch"], h["train_loss"], color=c, ls="--", lw=1.2, label=f"{name} train")
        axes[0].plot(h["epoch"], h["val_loss"], color=c, lw=2, label=f"{name} valid")
        axes[1].plot(h["epoch"], h["val_f1"], color=c, lw=2, marker="o", ms=3, label=name)
        axes[1].scatter(r["best_epoch"], r["best_val_macro_f1"], color=c, s=80, edgecolor="black", zorder=5)
    axes[0].set(title="Loss per epoch", xlabel="epoch", ylabel="cross-entropy loss")
    axes[1].set(title="Validation macro-F1 (circle = saved checkpoint)", xlabel="epoch", ylabel="macro-F1")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png")
    plt.close(fig)


def model_comparison(results):
    metrics = [("test_accuracy", "Accuracy"), ("test_macro_f1", "Macro-F1"), ("test_weighted_f1", "Weighted-F1")]
    x = np.arange(len(metrics))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, r in enumerate(results):
        vals = [r[m] for m, _ in metrics]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=COLORS[r["model"]], label=NAMES[r["model"]])
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], fontsize=8)
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_title("Test-set performance by model")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png")
    plt.close(fig)


def confusion_matrices(results):
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3.8))
    for ax, r in zip(np.atleast_1d(axes), results):
        cm = np.array(r["confusion_matrix"])
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if norm[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(LABELS)), LABELS)
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(NAMES[r["model"]])
    fig.suptitle("Confusion matrices on the test set (row-normalised)")
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrices.png")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    label_distribution()
    length_distribution()
    metrics_path = ROOT / "results" / "metrics.json"
    if metrics_path.exists():
        results = json.loads(metrics_path.read_text())["results"]
        training_curves(results)
        model_comparison(results)
        confusion_matrices(results)
    print(f"figures written to {FIG}")


if __name__ == "__main__":
    main()
