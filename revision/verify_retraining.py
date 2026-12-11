"""Independently verify the frozen split, checkpoint selection and held-out reports."""

import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(run_dir):
    protocol = load(run_dir / "protocol.json")
    sealed = load(run_dir / "selection_sealed.json")
    completion = load(run_dir / "results_complete.json")
    assert completion["models"] == len(protocol["conditions"]) == len(sealed)
    classes = protocol["classes"]
    categories = list(range(len(classes)))
    partitions = protocol["partitions"]
    all_ids = [sample for part in partitions.values() for sample in part["ids"]]
    assert len(all_ids) == len(set(all_ids)) == 983
    expected = partitions["heldout_date"]["ids"]
    assert len(expected) == completion["photos_per_model"] == 208
    assert [len(partitions[k]["ids"]) for k in ("training", "internal_validation", "heldout_date")] == [620, 155, 208]
    for field, date in (("training", "20210601"), ("internal_validation", "20210601"), ("heldout_date", "20210602")):
        assert all(date in sample for sample in partitions[field]["ids"])
    protocol_labels = dict(zip(classes, categories))
    with (run_dir / "comparison.csv").open(encoding="utf-8", newline="") as stream:
        summary = {row["model"]: row for row in csv.DictReader(stream)}
    assert len(summary) == completion["models"]

    for config in protocol["conditions"]:
        key = config["id"]
        folder = run_dir / key
        with (folder / "best_model.pth").open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == sealed[key]
        history = load(folder / "history.json")
        result = load(folder / "evaluation.json")
        assert (folder / "evaluation.json").stat().st_mtime_ns >= (run_dir / "selection_sealed.json").stat().st_mtime_ns
        assert result["checkpoint_sha256"] == sealed[key]
        assert [row["epoch"] for row in history] == list(range(1, len(history) + 1))
        assert len(history) <= protocol["settings"]["max_epochs"]
        best = max(history, key=lambda x: (x["internal_macro_f1"], -x["internal_loss"]))
        assert best["epoch"] == result["selected_epoch"] == int(summary[result["model"]]["selected_epoch"])
        metrics = result["metrics"]
        records = result["predictions"]
        assert [row["id"] for row in records] == expected
        labels = [row["true_index"] for row in records]
        predicted = [row["predicted_index"] for row in records]
        assert Counter(row["true_species"] for row in records) == partitions["heldout_date"]["class_support"]
        for row in records:
            assert row["true_index"] == protocol_labels[row["true_species"]]
            assert row["predicted_index"] == protocol_labels[row["predicted_species"]]
            assert len(row["logits"]) == len(classes)
            assert all(math.isfinite(x) for x in row["logits"])
            assert row["predicted_index"] == int(np.argmax(row["logits"]))
        matrix = confusion_matrix(labels, predicted, labels=categories)
        assert matrix.tolist() == metrics["confusion_counts_true_by_predicted"]
        assert np.allclose(matrix / matrix.sum(axis=1, keepdims=True), metrics["confusion_normalized_by_true_class"])
        assert metrics["accuracy"] == metrics["weighted"]["recall"] or math.isclose(
            metrics["accuracy"], metrics["weighted"]["recall"], rel_tol=1e-12,
        )
        assert metrics["accuracy"] == accuracy_score(labels, predicted)
        assert metrics["accuracy"] == float(summary[result["model"]]["accuracy"])
        for mode in ("macro", "weighted"):
            values = precision_recall_fscore_support(
                labels, predicted, labels=categories, average=mode, zero_division=0,
            )
            assert np.allclose(values[:3], [metrics[mode][name] for name in ("precision", "recall", "f1")])
        for perturbation in result["perturbations"].values():
            assert len(perturbation["predicted_indices"]) == 208
            assert set(perturbation["predicted_indices"]) <= set(categories)
        for filename in ("training_curves.png", "confusion_matrices.png"):
            with Image.open(folder / filename) as image:
                image.verify()
        print(f"{key}: checkpoint, epoch, 208 predictions, metrics and plots verified.")
    for filename in ("comparison.png", "attribution_examples.png", "robustness.png",
                     "efficiency.png", "augmentation_crop_examples.png"):
        with Image.open(run_dir / filename) as image:
            image.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    verify(parser.parse_args().run_dir)
