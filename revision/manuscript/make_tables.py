"""Export Tables 1-6 as CSV from the manuscript builder's table definitions."""
from collections import Counter
from csv import DictReader, writer
from pathlib import Path
import json

run = Path("revision/results/retraining_20261205")
out = Path("revision/manuscript/tables")
out.mkdir(exist_ok=True, parents=True)

def table(caption, columns, widths, values):
    number = caption.split(".")[0].split()[1]
    with (out / f"table_{number}.csv").open("w", encoding="utf-8", newline="") as f:
        w = writer(f)
        w.writerow(columns)
        w.writerows(values)

def read_csv(name):
    with (run / name).open(newline="", encoding="utf-8") as stream:
        return list(DictReader(stream))

protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
models = read_csv("comparison.csv")
by_model = {row["model"]: row for row in models}
display = {
    "Hybrid ViT without augmentation": "Hybrid ViT without augmentation",
    "Hybrid CNN + projected mean pool": "CNN + projected mean pooling",
    "Hybrid with uniform token mixing": "Hybrid with uniform token mixing",
}
model_names = [
    "Hybrid ViT", "Hybrid ViT without augmentation", "Hybrid CNN + projected mean pool",
    "Hybrid with uniform token mixing", "ResNet50", "VGG16", "VGG19", "ViT-B/16",
    "ConvNeXt-Tiny", "Swin-T",
]
classes = protocol["classes"]

def pct(value):
    return f"{100 * float(value):.2f}"

def fixed(value, places=2):
    return f"{float(value):.{places}f}"

partition_counts = [Counter(Path(identifier).parts[1] for identifier in protocol["partitions"][part]["ids"])
                    for part in ("training", "internal_validation", "heldout_date")]
table("Table 1. Distribution of photographs by species and partition.", ["Species", "Training", "Internal validation", "Final evaluation"],
      [1.57, 0.78, 1.20, 1.18],
      [[name, *(part[name] for part in partition_counts)] for name in classes] + [["Total", 620, 155, 208]])

table("Table 2. Common training settings for the ten configurations.", ["Parameter", "Value"], [2.0, 2.73], [
    ["Loss function", "Multiclass cross-entropy"],
    ["Optimizer and learning rate", "Adam, 0.0001"],
    ["Effective batch size", "32 (microbatches of 8)"],
    ["Maximum epochs", "30"],
    ["Early stopping patience", "5 epochs"],
    ["Checkpoint selection", "Highest internal macro F1-score"],
    ["Seed", "42"],
])

per_class = [row for row in read_csv("per_species.csv") if row["model"] == "Hybrid ViT"]
table("Table 3. Performance of the Hybrid ViT for each species on the evaluation set.", ["Species", "Images", "Precision (%)", "Recall (%)", "F1-score (%)"], [1.16, 0.79, 0.93, 0.93, 0.92],
      [[row["species"], row["support"], *(pct(row[key]) for key in ("precision","recall","f1"))] for row in per_class])

table("Table 4. Classification performance on the evaluation set. All metrics are expressed as percentages.", ["Model", "Correct", "Accuracy", "Weighted F1", "Macro F1"], [1.93, 0.63, 0.71, 0.75, 0.71],
      [[display.get(name, name), by_model[name]["correct"], *(pct(by_model[name][key]) for key in ("accuracy","weighted_f1","macro_f1"))] for name in model_names])

robustness = {(row["model"], row["condition"]): row["macro_f1"] for row in read_csv("robustness.csv")}
table("Table 5. Macro F1-score (%) under the three image perturbations.", ["Model", "Clean", "Brightness", "Noise", "Blur"], [2.0, 0.61, 0.82, 0.65, 0.65],
      [[display.get(name, name), *(pct(robustness[name, cond]) for cond in ("clean","brightness_0.7","gaussian_noise_10","gaussian_blur_1.5"))] for name in model_names])

table("Table 6. Checkpoint size and computational measurements. GFLOPs are the operations instrumented by the profiler.",
      ["Model", "Params (M)", "Size (MiB)", "Latency (ms)", "Images/s", "GFLOPs"], [1.73, 0.55, 0.60, 0.64, 0.59, 0.62],
      [[display.get(name, name), fixed(float(by_model[name]["parameters"]) / 1e6), fixed(by_model[name]["checkpoint_mib"], 1),
        fixed(by_model[name]["gpu_batch1_median_ms"]), fixed(by_model[name]["gpu_batch32_images_per_sec"], 1),
        fixed(by_model[name]["instrumented_gflops"])] for name in model_names])

