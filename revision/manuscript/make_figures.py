"""Adapted for distribution. The revised Figure 3 is drawn separately."""
from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

out = Path(sys.argv[1]) if len(sys.argv)>1 else Path("revision/manuscript")
out.mkdir(parents=True, exist_ok=True)
run = Path("revision/results/retraining_20261205")
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def flow(name, steps):
    fig, ax = plt.subplots(figsize=(4.7, 0.49 * len(steps) + 0.14))
    ax.set_xlim(0, 4.7)
    ax.set_ylim(0, len(steps))
    ax.axis("off")
    for i, (label, description) in enumerate(reversed(steps)):
        rectangle = FancyBboxPatch((0.15, i + 0.14), 4.4, 0.72, boxstyle="round,pad=0.02,rounding_size=0.06", ec="#254760", fc="#f1f5f8", lw=0.8)
        ax.add_patch(rectangle)
        ax.text(2.35, i + 0.61, label, ha="center", va="center", fontweight="bold")
        ax.text(2.35, i + 0.30, description, ha="center", va="center", fontsize=9)
        if i > 0:
            ax.annotate("", (2.35, i - 0.13), (2.35, i + 0.14), arrowprops={"arrowstyle": "->", "color": "#254760", "lw": 0.9, "shrinkA": 0, "shrinkB": 0})
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out / name, dpi=360)
    plt.close(fig)

flow("preprocessing.png", [
    ("Input", "RGB photograph at 224 × 224 pixels"),
    ("Augmented training", "Horizontal and vertical flips, rotation, resized crop"),
    ("Model input", "224 × 224 RGB tensor with ImageNet normalization"),
])
with (run / "hybrid_aug/epoch_history.csv").open(newline="", encoding="utf-8") as stream:
    epochs = list(csv.DictReader(stream))
with (run / "hybrid_aug/evaluation.json").open(encoding="utf-8") as stream:
    import json
    selected = json.load(stream)["selected_epoch"]
x = [int(row["epoch"]) for row in epochs]
fig, axes = plt.subplots(1, 2, figsize=(4.7, 2.08), layout="constrained")
for ax, ylabel, entries in [
    (axes[0], "Accuracy (%)", [("train_accuracy", "Training"), ("internal_accuracy", "Internal validation")]),
    (axes[1], "Cross-entropy", [("train_loss", "Training"), ("internal_loss", "Internal validation")]),
]:
    for (key, label), color in zip(entries, ("#355c7d", "#a24c2c")):
        ax.plot(x, [float(row[key]) * (100 if key.endswith("accuracy") else 1) for row in epochs], label=label, color=color, lw=1.35)
    ax.axvline(selected, color="#666666", ls="--", lw=0.85)
    ax.set(xlabel="Epoch", ylabel=ylabel, xticks=[1, 5, 10, 15])
    ax.grid(axis="y", color="#dfdfdf", lw=0.6)
axes[0].legend(loc="lower right", frameon=False, fontsize=7.7)
fig.savefig(out / "curves.png", dpi=360)
plt.close(fig)

with (run / "hybrid_aug/confusion_counts.csv").open(newline="", encoding="utf-8") as stream:
    counts = list(csv.DictReader(stream))
classes = [row["true_species"] for row in counts]
matrix = np.array([[int(row[label]) for label in classes] for row in counts])
fig, ax = plt.subplots(figsize=(4.65, 4.18), layout="constrained")
heat = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=25)
ax.set_xticks(range(10), classes, rotation=52, ha="right", fontsize=8)
ax.set_yticks(range(10), classes, fontsize=8)
ax.set(xlabel="Predicted species", ylabel="True species")
ax.tick_params(length=0)
for i in range(10):
    for j in range(10):
        if matrix[i, j]:
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="white" if matrix[i, j] >= 14 else "#132738", fontsize=9)
fig.colorbar(heat, ax=ax, fraction=0.038, pad=0.035, label="Photographs")
fig.savefig(out / "confusion.png", dpi=360)

if not all((run / f).is_file() for f in ("attribution_examples.png","augmentation_crop_examples.png")):
    print("Figures 2, 4 and 5 saved. Figures 6 and 7 require the two photographic panels listed in README.md.")
    sys.exit(0)

from PIL import Image

original = np.asarray(Image.open(run / "attribution_examples.png"))
fig, axes = plt.subplots(2, 5, figsize=(4.68, 2.13))
fig.subplots_adjust(left=0.01, right=0.99, top=0.89, bottom=0.03, wspace=0.08, hspace=0.22)
for j, name in enumerate(("Original", "Hybrid ViT", "ResNet50", "VGG19", "ViT-B/16")):
    axes[0, j].set_title(name, fontsize=8.8, pad=3)
    for i, top in enumerate((55, 423)):
        left = 39 + 384 * j
        ax = axes[i, j]
        ax.imshow(original[top:top+306, left:left+307])
        ax.axis("off")
fig.savefig(out / "attributions_paper.png", dpi=360)
plt.close(fig)

original = np.asarray(Image.open(run / "augmentation_crop_examples.png"))
fig, axes = plt.subplots(1, 4, figsize=(4.68, 1.24))
fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.01, wspace=0.1)
for i, (ax, name) in enumerate(zip(axes, ("Parsley", "Beetroot", "Beetroot", "Eggplant"))):
    left = 23 + 400 * i
    ax.imshow(original[55:409, left:left+355])
    ax.set_title(name, fontsize=8.8, pad=2)
    ax.axis("off")
fig.savefig(out / "crops_paper.png", dpi=360)
plt.close(fig)
