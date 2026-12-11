"""Held-out predictions, computational measurements, and plots from sealed checkpoints."""

import csv
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import Dataset

from retrain_models import build_model
from run_retraining import MANIFEST, PhotoDataset, data_loader, digest, read_json, score, write_json


CORRUPTIONS = ("brightness_0.7", "gaussian_noise_10", "gaussian_blur_1.5")


def csv_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class CorruptedPhotos(Dataset):
    def __init__(self, source, name):
        self.source = source
        self.rows = source.rows
        self.name = name

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image = self.source.images[index]
        if self.name == "brightness_0.7":
            image = ImageEnhance.Brightness(image).enhance(0.7)
        elif self.name == "gaussian_blur_1.5":
            image = image.filter(ImageFilter.GaussianBlur(1.5))
        elif self.name == "gaussian_noise_10":
            rgb = np.asarray(image, dtype=np.float32)
            rng = np.random.default_rng(42000 + index)
            image = Image.fromarray(np.clip(rgb + rng.normal(0, 10, rgb.shape), 0, 255).astype(np.uint8))
        return self.source.transform(image), self.rows[index]["historical_index_candidate"]


def read_model(config, classes, folder, expected_hash):
    best = folder / "best_model.pth"
    if digest(best) != expected_hash:
        raise ValueError(f"Selected checkpoint changed: {best}")
    state = torch.load(best, map_location="cpu", weights_only=True)
    if state["condition"] != config["id"]:
        raise ValueError(f"Unexpected checkpoint condition: {best}")
    model = build_model(config["family"], len(classes))
    model.load_state_dict(state["model"], strict=True)
    return model.cuda().eval(), state["epoch"]


def gpu_timing(model, inputs, runs):
    durations = []
    with torch.inference_mode():
        for _ in range(5):
            model(inputs)
        torch.cuda.synchronize()
        for _ in range(runs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            model(inputs)
            end.record()
            end.synchronize()
            durations.append(start.elapsed_time(end))
    return durations


def benchmark(model, folder, heldout):
    parameters = sum(p.numel() for p in model.parameters())
    size = (folder / "best_model.pth").stat().st_size
    single = torch.zeros(1, 3, 224, 224, device="cuda")
    batch = single.repeat(32, 1, 1, 1)
    torch.cuda.reset_peak_memory_stats()
    single_times = gpu_timing(model, single, 20)
    batch_times = gpu_timing(model, batch, 10)
    peak = torch.cuda.max_memory_allocated()
    end_to_end_times = []
    with torch.inference_mode():
        for _ in range(5):
            before = perf_counter()
            images, _ = next(iter(data_loader(heldout)))
            model(images.cuda()).cpu()
            torch.cuda.synchronize()
            end_to_end_times.append(perf_counter() - before)
    del single, batch

    model.cpu()
    fast = torch.backends.mha
    prior = fast.get_fastpath_enabled()
    fast.set_fastpath_enabled(False)
    try:
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True,
        ) as profile:
            model(torch.zeros(1, 3, 224, 224))
    finally:
        fast.set_fastpath_enabled(prior)
        model.cuda()
    ops = {event.key: int(event.flops) for event in profile.key_averages() if event.flops}
    return {
        "parameters": parameters,
        "checkpoint_bytes": size,
        "checkpoint_mib": size / 2**20,
        "gpu_batch1_median_ms": float(np.median(single_times)),
        "gpu_batch1_p95_ms": float(np.percentile(single_times, 95)),
        "gpu_batch32_images_per_sec": 32000.0 / float(np.median(batch_times)),
        "preprocess_and_inference_batch32_ms": float(np.median(end_to_end_times)) * 1000,
        "peak_torch_allocated_mib": peak / 2**20,
        "instrumented_gflops": sum(ops.values()) / 1e9,
        "instrumented_flops_by_op": ops,
    }


def plot_history(path, history, chosen):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout="constrained")
    for ax, title, fields in [
        (axes[0], "Cross-entropy", (("train_loss", "Training"), ("internal_loss", "Internal validation"))),
        (axes[1], "Accuracy", (("train_accuracy", "Training"), ("internal_accuracy", "Internal validation"))),
        (axes[2], "Macro F1", (("internal_macro_f1", "Internal validation"),)),
    ]:
        for key, label in fields:
            ax.plot(epochs, [row[key] for row in history], label=label)
        ax.axvline(chosen, color="#555555", linestyle="--", label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel=title)
        ax.legend(fontsize=7)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_confusion(path, classes, metrics):
    counts = metrics["confusion_counts_true_by_predicted"]
    normalized = metrics["confusion_normalized_by_true_class"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), layout="constrained")
    for ax, values, title in zip(axes, [counts, normalized], ["Image counts", "Normalized by true class"]):
        limit = np.max(values) if title == "Image counts" else 1
        image = ax.imshow(values, cmap="Blues", vmin=0, vmax=limit)
        for row in range(len(classes)):
            for col in range(len(classes)):
                value = values[row][col]
                ax.text(col, row, str(value) if title == "Image counts" else f"{value:.2f}",
                        ha="center", va="center", fontsize=7,
                        color="white" if value > limit * 0.57 else "#1c2430")
        ax.set(xticks=range(len(classes)), yticks=range(len(classes)), yticklabels=classes,
               title=title, xlabel="Predicted species", ylabel="True species")
        ax.set_xticklabels(classes, rotation=50, ha="right")
        fig.colorbar(image, ax=ax, fraction=0.042)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_comparison(path, models):
    labels = [row["model"] for row in models]
    positions = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), layout="constrained")
    for ax, title, field in [(axes[0], "Accuracy", "accuracy"), (axes[1], "Macro F1", "macro_f1")]:
        values = [100 * row[field] for row in models]
        bars = ax.barh(positions, values, color="#2b678b")
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.set(xlim=(0, 108), xlabel=f"{title} (%)", yticks=positions, yticklabels=labels)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_robustness(path, results):
    conditions = ["Clean", "Brightness ×0.7", "Gaussian noise", "Gaussian blur"]
    values = np.array([
        [result["metrics"]["macro"]["f1"]]
        + [result["perturbations"][name]["macro_f1"] for name in CORRUPTIONS]
        for result in results
    ]) * 100
    fig, ax = plt.subplots(figsize=(7.8, 5.6), layout="constrained")
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set(xticks=np.arange(len(conditions)), xticklabels=conditions,
           yticks=np.arange(len(results)), yticklabels=[row["model"] for row in results])
    ax.tick_params(axis="x", rotation=18)
    for row in range(len(results)):
        for col in range(len(conditions)):
            value = values[row, col]
            ax.text(col, row, f"{value:.1f}", ha="center", va="center",
                    color="white" if value > 57 else "#18212a", fontsize=8)
    fig.colorbar(image, ax=ax, label="Macro F1 (%)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_efficiency(path, rows):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained")
    for ax, field, title, scale in [
        (axes[0], "gpu_batch1_median_ms", "RTX 4060 Ti batch-1 median (ms)", 1),
        (axes[1], "parameters", "Parameters (millions)", 1e6),
    ]:
        values = [row[field] / scale for row in rows]
        bars = ax.barh(np.arange(len(rows)), values, color="#427085")
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7)
        ax.set(yticks=np.arange(len(rows)), yticklabels=[row["model"] for row in rows], xlabel=title,
               xlim=(0, 1.22 * max(values)))
        ax.invert_yaxis()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def augmentation_diagnostics(run_dir, protocol):
    """Measure an intensity-based proxy for foreground retention on training photos."""
    ids = set(protocol["partitions"]["training"]["ids"])
    rows = [row for row in read_json(MANIFEST)["images"] if row["id"] in ids]
    data = PhotoDataset(rows, augment=True)
    flip_horizontal, flip_vertical, rotation, crop = data.transform.transforms[:4]
    samples = []
    rendered = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4200)
        for row, original in zip(rows, data.images):
            oriented = rotation(flip_vertical(flip_horizontal(original)))
            top, left, height, width = crop.get_params(oriented, crop.scale, crop.ratio)
            proxy = np.asarray(oriented).min(axis=2) < 200
            cropped = proxy[top:top + height, left:left + width]
            retention = float(cropped.sum() / proxy.sum()) if proxy.any() else None
            painted = oriented.copy()
            ImageDraw.Draw(painted).rectangle((left, top, left + width - 1, top + height - 1), outline="#e73123", width=3)
            samples.append({
                "id": row["id"], "species": row["species"], "proxy_foreground_retained": retention,
                "crop_proxy_foreground_fraction": float(cropped.mean()),
            })
            if retention is not None:
                rendered.append((retention, painted, row["species"]))
    csv_rows(run_dir / "augmentation_crop_diagnostics.csv", samples)
    valid = [row["proxy_foreground_retained"] for row in samples if row["proxy_foreground_retained"] is not None]
    write_json(run_dir / "augmentation_crop_diagnostics.json", {
        "training_photos": len(samples), "draws_per_photo": 1,
        "proxy": "At least one RGB channel below 200, after flip or rotation and before cropping.",
        "median_retained": float(np.median(valid)) if valid else None,
        "crops_below_1pct_proxy_foreground": sum(row["crop_proxy_foreground_fraction"] < 0.01 for row in samples),
        "interpretation": "Intensity proxy for a sampled crop; not a biological segmentation or gradient measurement.",
    })
    if rendered:
        fig, axes = plt.subplots(1, min(len(rendered), 4), figsize=(10, 2.6), layout="constrained", squeeze=False)
        for ax, (retention, image, species) in zip(axes[0], sorted(rendered, key=lambda row: row[0])[:4]):
            ax.imshow(image)
            ax.set_title(f"{species}\n{retention:.0%} proxy retained", fontsize=8)
            ax.axis("off")
        fig.savefig(run_dir / "augmentation_crop_examples.png", dpi=160)
        plt.close(fig)


def macro_f1(y_true, y_pred, n_classes):
    cm = np.bincount(n_classes * y_true + y_pred, minlength=n_classes**2).reshape(n_classes, n_classes)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2 * cm.diagonal(), denom, out=np.zeros(n_classes), where=denom != 0)
    return float(f1.mean())


def resampling(results, classes):
    first = results[0]["predictions"]
    y = np.array([row["true_index"] for row in first])
    images_by_class = [np.flatnonzero(y == index) for index in range(len(classes))]
    preds = np.array([[row["predicted_index"] for row in result["predictions"]] for result in results])
    rng = np.random.default_rng(42)
    replicates = []
    for _ in range(1000):
        sample = np.concatenate([rng.choice(index, len(index), replace=True) for index in images_by_class])
        replicates.append([macro_f1(y[sample], pred[sample], len(classes)) for pred in preds])
    array = np.array(replicates)
    rows = []
    for index, result in enumerate(results):
        low, high = np.percentile(array[:, index], [2.5, 97.5])
        dl, dh = np.percentile(array[:, 0] - array[:, index], [2.5, 97.5])
        rows.append({
            "model": result["model"], "macro_f1_photo_p025": float(low), "macro_f1_photo_p975": float(high),
            "hybrid_minus_model_photo_p025": float(dl), "hybrid_minus_model_photo_p975": float(dh),
        })
    return rows


def normalized_map(array):
    maximum = float(array.max())
    return array / maximum if maximum > 0 else array


def attribution(model, image, architecture):
    reference = image[None].cuda().requires_grad_(True)
    layer = {
        "hybrid": lambda: model.cnn.layer4,
        "resnet50": lambda: model.layer4,
        "vgg19": lambda: model.features[-1],
    }.get(architecture)
    if layer is None:
        outputs = model(reference)
        gradient, = torch.autograd.grad(outputs.max(), reference)
        values = (gradient * reference).detach().abs().sum(dim=1)[0]
        return normalized_map(values.cpu().numpy()), "Gradient × input"
    activations = []
    handle = layer().register_forward_hook(lambda _, __, value: activations.append(value))
    try:
        outputs = model(reference)
        features = activations[0]
        gradient, = torch.autograd.grad(outputs.max(), features)
        cam = torch.relu((features * gradient.mean(dim=(2, 3), keepdim=True)).sum(dim=1, keepdim=True))
        values = torch.nn.functional.interpolate(cam, (224, 224), mode="bilinear", align_corners=False)
        return normalized_map(values.detach().cpu().numpy()[0, 0]), "Grad-CAM"
    finally:
        handle.remove()


def plot_attributions(folder, protocol, dataset, results, selected):
    checks = {"hybrid_aug", "resnet50", "vgg19", "vit_b16"}
    hybrid = next(row for row in results if row["id"] == "hybrid_aug")
    ids = hybrid["predictions"]
    indices = [next(i for i, row in enumerate(ids) if row["true_species"] == species)
               for species in ("Asparagus", "Okra")]
    error = next((i for i, row in enumerate(ids) if row["predicted_index"] != row["true_index"]), None)
    if error is not None and error not in indices:
        indices.append(error)
    configs = [c for c in protocol["conditions"] if c["id"] in checks]
    fig, axes = plt.subplots(len(indices), len(configs) + 1, figsize=(12, len(indices) * 2.3),
                             layout="constrained", squeeze=False)
    for index, ax in zip(indices, axes[:, 0]):
        ax.imshow(dataset.images[index])
        ax.set_title(f"True: {ids[index]['true_species']}")
        ax.axis("off")
    examples = []
    for col, config in enumerate(configs, start=1):
        model, _ = read_model(config, protocol["classes"], folder / config["id"], selected[config["id"]])
        predictions = next(r["predictions"] for r in results if r["id"] == config["id"])
        for index, ax in zip(indices, axes[:, col]):
            screen, mode = attribution(model, dataset[index][0], config["family"])
            ax.imshow(dataset.images[index])
            ax.imshow(screen, cmap="inferno", alpha=0.50, vmin=0, vmax=1)
            ax.set_title(f"{config['label']} · {mode}\nPredicted: {predictions[index]['predicted_species']}", fontsize=8)
            ax.axis("off")
            examples.append({"id": ids[index]["id"], "model": config["id"], "method": mode})
        del model
    fig.savefig(folder / "attribution_examples.png", dpi=160)
    plt.close(fig)
    write_json(folder / "attribution_examples.json", examples)


def write_report(run_dir, protocol, rows):
    def pct(value):
        return f"{100 * value:.2f}%".replace(".", ",")

    by_name = {row["model"]: row for row in rows}
    hybrid = by_name["Hybrid ViT"]
    leading = max(rows, key=lambda row: row["macro_f1"])
    lines = [
        "# Reavaliação retrospectiva entre datas",
        "",
        f"Cada uma das {len(rows)} configurações foi ajustada uma vez. A seleção de pesos usou as "
        "155 fotos internas de 01/06/2021. A avaliação final usou 208 fotos de 02/06/2021, abertas "
        "pelo avaliador após o selamento dos checkpoints.",
        "",
        f"O Hybrid ViT com aumento obteve **{pct(hybrid['accuracy'])} de acurácia** "
        f"({hybrid['correct']}/208) e **{pct(hybrid['macro_f1'])} de F1 macro**. "
        f"O maior F1 macro observado foi o de **{leading['model']} ({pct(leading['macro_f1'])})**.",
        "",
        "| Modelo | Época selecionada / executadas | Acertos / 208 | Acurácia | Precision ponderada | Recall ponderado | F1 ponderado | F1 macro |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        columns = " | ".join(pct(row[key]) for key in (
            "accuracy", "weighted_precision", "weighted_recall", "weighted_f1", "macro_f1",
        ))
        lines.append(
            f"| {row['model']} | {row['selected_epoch']} / {row['epochs_run']} | {row['correct']} / 208 | {columns} |"
        )
    lines += [
        "",
        "## Figuras e tabelas",
        "",
        "- [Comparação por acurácia e F1 macro](comparison.png) · [Tabela completa](comparison.csv)",
        "- [Métricas por espécie](per_species.csv) · [Ablações do híbrido](ablation_comparison.csv)",
        "- [Robustez às perturbações](robustness.png) · [Resultados por condição](robustness.csv)",
        "- [Latência e parâmetros](efficiency.png) · [Exemplos de atribuição](attribution_examples.png)",
        "- [Auditoria do recorte no treino](augmentation_crop_diagnostics.json) · [Exemplos](augmentation_crop_examples.png)",
        "- [Reamostragem pareada de fotos](descriptive_photo_resampling.csv) · [Protocolo congelado](protocol.json)",
        "",
        "Cada linha abaixo leva às curvas de treino e validação interna, à matriz do segundo dia e "
        "ao arquivo de avaliação com uma predição por foto, logits, métricas e medições computacionais.",
        "",
    ]
    for condition in protocol["conditions"]:
        path = condition["id"]
        lines.append(f"- **{condition['label']}** — [curvas]({path}/training_curves.png) · "
                     f"[matrizes]({path}/confusion_matrices.png) · [predições e métricas]({path}/evaluation.json)")
    lines += [
        "",
        "## Alcance",
        "",
        "O segundo dia já participou da seleção nas execuções históricas. A presente rodada separa "
        "as decisões de treino desse dia, dentro de uma reanálise retrospectiva. Os lotes físicos "
        "seguem sem identificação. A reamostragem de fotos descreve sensibilidade dentro do conjunto observado. "
        "A estabilidade entre seeds, a generalização entre lotes e o desempenho embarcado seguem em aberto.",
        "",
        "[Método e condições](../../protocol/REAVALIACAO_ENTRE_DATAS.md) · "
        "[Hashes dos pesos selecionados](selection_sealed.json)",
        "",
    ]
    (run_dir / "RELATORIO.md").write_text("\n".join(lines), encoding="utf-8")


def generate_results(run_dir, protocol, rows, selected):
    classes = protocol["classes"]
    original = PhotoDataset(rows)
    clean_loader = data_loader(original)
    results = []
    summary, per_class, robustness = [], [], []
    for config in protocol["conditions"]:
        key = config["id"]
        target = run_dir / key
        path = target / "evaluation.json"
        if path.exists():
            result = read_json(path)
            if result["checkpoint_sha256"] != selected[key]:
                raise ValueError(f"Evaluation cache belongs to a different checkpoint: {path}")
        else:
            print(f"Evaluating the reserved date: {config['label']}", flush=True)
            model, best_epoch = read_model(config, classes, target, selected[key])
            metrics, predictions = score(model, clean_loader, classes)
            perturbations = {}
            for name in CORRUPTIONS:
                corrupted, corrupted_predictions = score(model, data_loader(CorruptedPhotos(original, name)), classes)
                perturbations[name] = {
                    "accuracy": corrupted["accuracy"], "macro_f1": corrupted["macro"]["f1"],
                    "predicted_indices": [row["predicted_index"] for row in corrupted_predictions],
                }
            efficiency = benchmark(model, target, original)
            result = {
                "id": key, "model": config["label"], "checkpoint_sha256": selected[key],
                "selected_epoch": best_epoch, "scope": protocol["heldout_scope"],
                "metrics": metrics, "predictions": predictions, "perturbations": perturbations,
                "efficiency": efficiency,
            }
            write_json(path, result)
            del model
            torch.cuda.empty_cache()
        ids = [row["id"] for row in result["predictions"]]
        if ids != protocol["partitions"]["heldout_date"]["ids"]:
            raise ValueError(f"Wrong held-out population in {path}")
        results.append(result)
        history = read_json(target / "history.json")
        metrics = result["metrics"]
        best_epoch = result["selected_epoch"]
        plot_history(target / "training_curves.png", history, best_epoch)
        plot_confusion(target / "confusion_matrices.png", classes, metrics)
        csv_rows(target / "epoch_history.csv", history)
        csv_rows(target / "confusion_counts.csv", [
            {"true_species": species, **dict(zip(classes, counts))}
            for species, counts in zip(classes, metrics["confusion_counts_true_by_predicted"])
        ])
        csv_rows(target / "confusion_normalized.csv", [
            {"true_species": species, **dict(zip(classes, counts))}
            for species, counts in zip(classes, metrics["confusion_normalized_by_true_class"])
        ])
        summary.append({
            "model": config["label"], "selected_epoch": best_epoch, "epochs_run": len(history),
            "images": metrics["images"], "correct": metrics["correct"], "loss": metrics["loss"],
            "accuracy": metrics["accuracy"], "macro_f1": metrics["macro"]["f1"],
            "weighted_precision": metrics["weighted"]["precision"],
            "weighted_recall": metrics["weighted"]["recall"], "weighted_f1": metrics["weighted"]["f1"],
            "fit_and_internal_validation_seconds": sum(row["seconds"] for row in history),
            **{name: value for name, value in result["efficiency"].items() if name != "instrumented_flops_by_op"},
        })
        per_class.extend({"model": config["label"], "species": species, **values}
                         for species, values in metrics["per_class"].items())
        robustness.append({"model": config["label"], "condition": "clean",
                           "accuracy": metrics["accuracy"], "macro_f1": metrics["macro"]["f1"]})
        robustness.extend({"model": config["label"], "condition": name, "accuracy": values["accuracy"],
                           "macro_f1": values["macro_f1"]} for name, values in result["perturbations"].items())
    csv_rows(run_dir / "comparison.csv", summary)
    csv_rows(run_dir / "per_species.csv", per_class)
    csv_rows(run_dir / "robustness.csv", robustness)
    csv_rows(run_dir / "descriptive_photo_resampling.csv", resampling(results, classes))
    reference = next(result for result in results if result["id"] == "hybrid_aug")
    csv_rows(run_dir / "ablation_comparison.csv", [
        {
            "variant": result["model"],
            "heldout_accuracy": result["metrics"]["accuracy"],
            "heldout_macro_f1": result["metrics"]["macro"]["f1"],
            "full_minus_variant_macro_f1": reference["metrics"]["macro"]["f1"] - result["metrics"]["macro"]["f1"],
            "parameters": result["efficiency"]["parameters"],
        }
        for result in results if result["id"].startswith("hybrid_")
    ])
    plot_comparison(run_dir / "comparison.png", summary)
    plot_robustness(run_dir / "robustness.png", results)
    plot_efficiency(run_dir / "efficiency.png", summary)
    augmentation_diagnostics(run_dir, protocol)
    if not (run_dir / "attribution_examples.json").exists():
        plot_attributions(run_dir, protocol, original, results, selected)
    write_report(run_dir, protocol, summary)
    write_json(run_dir / "results_complete.json", {
        "models": len(results), "photos_per_model": len(rows),
        "heldout_scope": protocol["heldout_scope"],
        "uncertainty_scope": "Stratified paired photographic resampling; descriptive only; no CI for new lots or sessions.",
        "compute_scope": "GPU inference FP32; CPU profiler instrumented FLOPs; operation coverage in evaluation JSON.",
        "reporting_code_sha256": digest(Path(__file__)),
    })
    print(f"Complete results: {run_dir}", flush=True)
