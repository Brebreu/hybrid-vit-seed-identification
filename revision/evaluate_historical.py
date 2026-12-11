"""Recover selection-validation predictions from the six historical checkpoints."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import platform
import sys


REVISION_DIR = Path(__file__).resolve().parent
HISTORICAL_HITS = {
    "ResNet50": 182,
    "ViT-B/16": 170,
    "VGG16": 185,
    "VGG19": 199,
    "Hybrid ViT": 186,
    "Hybrid ViT without augmentation": 174,
}


def validation_inputs(manifest):
    evaluation = manifest["evaluation"]
    role = evaluation["eligible_image_role"]
    if role != "selection_validation" or evaluation["independent_test"] is not False:
        raise ValueError("This evaluator only accepts historical selection validation.")

    class_map = manifest["class_map"]["historical_index_to_species"]
    classes = [row["current_directory"] for row in class_map]
    if [row["index"] for row in class_map] != list(range(len(classes))):
        raise ValueError("Historical class indices must be ordered and consecutive.")
    if len(classes) != 10 or len(set(classes)) != len(classes):
        raise ValueError("Expected ten distinct species.")
    indices = {name: index for index, name in enumerate(classes)}

    rows = [row for row in manifest["images"] if row["role"] == role]
    if len(rows) != 208 or len({row["id"] for row in rows}) != 208:
        raise ValueError("Expected 208 distinct historical validation images.")
    support = Counter(row["species"] for row in rows)
    if support != evaluation["validation_support"] or set(support) != set(classes):
        raise ValueError("Validation support differs from the manifest class counts.")
    for row in rows:
        path = Path(row["path"])
        if path.parent.name != row["species"] or path.parent.parent.name != "Validation":
            raise ValueError(f"Unexpected path for {row['id']}.")
        if row["historical_index_candidate"] != indices[row["species"]]:
            raise ValueError(f"Class index mismatch for {row['id']}.")
    return classes, rows


def classification_metrics(predictions, classes, expected_support):
    class_count = len(classes)
    if len(predictions) != len({row["id"] for row in predictions}):
        raise ValueError("There is more than one prediction for at least one image.")
    matrix = [[0] * class_count for _ in classes]
    for row in predictions:
        true_index = row["true_index"]
        predicted_index = row["predicted_index"]
        if not (0 <= true_index < class_count and 0 <= predicted_index < class_count):
            raise ValueError(f"Invalid class index for {row['id']}.")
        matrix[true_index][predicted_index] += 1

    supports = [sum(row) for row in matrix]
    if dict(zip(classes, supports)) != expected_support:
        raise ValueError("The confusion matrix has unexpected class support.")
    total = sum(supports)
    if not total:
        raise ValueError("Cannot evaluate an empty sample set.")

    per_class = {}
    correct = 0
    for index, species in enumerate(classes):
        hits = matrix[index][index]
        support = supports[index]
        predicted = sum(row[index] for row in matrix)
        per_class[species] = {
            "support": support,
            "predicted": predicted,
            "precision": hits / predicted if predicted else 0.0,
            "recall": hits / support if support else 0.0,
            "f1": 2 * hits / (support + predicted) if support + predicted else 0.0,
        }
        correct += hits

    macro = {}
    weighted = {}
    for metric in ("precision", "recall", "f1"):
        macro[metric] = sum(row[metric] for row in per_class.values()) / class_count
        weighted[metric] = sum(row[metric] * row["support"] for row in per_class.values()) / total
    accuracy = correct / total
    if not math.isclose(accuracy, weighted["recall"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("Weighted recall and accuracy must agree on this population.")

    normalized = [
        [value / support for value in row] if support else [0.0] * class_count
        for row, support in zip(matrix, supports)
    ]
    if any(not math.isclose(sum(row), float(support > 0)) for row, support in zip(normalized, supports)):
        raise ValueError("Invalid row-normalized confusion matrix.")
    return {
        "images": total,
        "correct": correct,
        "accuracy": accuracy,
        "macro": macro,
        "weighted": weighted,
        "per_class": per_class,
        "confusion_counts_true_by_predicted": matrix,
        "confusion_normalized_by_true_class": normalized,
    }


def historical_models(model_name, class_count):
    import torch
    from torch import nn
    from torchvision import models

    class HybridViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = models.resnet50(weights=None)
            self.cnn.fc = nn.Identity()
            self.patch_to_embedding = nn.Linear(2048, 768)
            self.class_token = nn.Parameter(torch.zeros(1, 1, 768))
            self.positional_embedding = nn.Parameter(torch.zeros(1, 50, 768))
            encoder = nn.TransformerEncoderLayer(
                d_model=768, nhead=12, dim_feedforward=3072, batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder, num_layers=12)
            self.mlp_head = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, class_count))

        def forward(self, images):
            features = self.cnn.conv1(images)
            features = self.cnn.bn1(features)
            features = self.cnn.relu(features)
            features = self.cnn.maxpool(features)
            features = self.cnn.layer1(features)
            features = self.cnn.layer2(features)
            features = self.cnn.layer3(features)
            features = self.cnn.layer4(features)
            tokens = self.patch_to_embedding(features.flatten(2).transpose(1, 2))
            cls_token = self.class_token.expand(features.shape[0], -1, -1)
            sequence = torch.cat((cls_token, tokens), dim=1) + self.positional_embedding
            return self.mlp_head(self.transformer(sequence)[:, 0])

    class WrappedModel(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, images):
            return self.model(images)

    if model_name in {"Hybrid ViT", "Hybrid ViT without augmentation"}:
        return HybridViT()
    if model_name == "ResNet50":
        base = models.resnet50(weights=None)
        base.fc = nn.Linear(base.fc.in_features, class_count)
    elif model_name == "ViT-B/16":
        base = models.vit_b_16(weights=None)
        base.heads[-1] = nn.Linear(base.heads[-1].in_features, class_count)
    elif model_name in {"VGG16", "VGG19"}:
        constructor = models.vgg16 if model_name == "VGG16" else models.vgg19
        base = constructor(weights=None)
        base.classifier[6] = nn.Linear(base.classifier[6].in_features, class_count)
    else:
        raise ValueError(f"Unknown historical model: {model_name}")
    return WrappedModel(base)


def prepare_images(rows):
    from PIL import Image
    import torch
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    inputs = []
    for row in rows:
        content = Path(row["path"]).read_bytes()
        if sha256(content).hexdigest() != row["sha256"]:
            raise ValueError(f"Image hash mismatch: {row['id']}")
        with Image.open(BytesIO(content)) as image:
            if image.size != (224, 224):
                raise ValueError(f"Unexpected image size: {row['id']}")
            inputs.append(transform(image.convert("RGB")))
    return torch.stack(inputs)


def evaluate_checkpoint(checkpoint, images, rows, classes, batch_size, device):
    import torch

    path = Path(checkpoint["path"])
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != checkpoint["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {path}")
    model = historical_models(checkpoint["model"], len(classes))
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    model.to(device).eval()

    predictions = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            logits = model(images[start:start + batch_size].to(device)).cpu()
            if logits.shape != (len(batch), len(classes)) or not torch.isfinite(logits).all():
                raise ValueError(f"Invalid model outputs for {checkpoint['model']}.")
            for row, scores, predicted in zip(batch, logits.tolist(), logits.argmax(dim=1).tolist()):
                predictions.append({
                    "id": row["id"],
                    "image_sha256": row["sha256"],
                    "true_index": row["historical_index_candidate"],
                    "true_species": row["species"],
                    "predicted_index": predicted,
                    "predicted_species": classes[predicted],
                    "logits": scores,
                })
    if [row["id"] for row in predictions] != [row["id"] for row in rows]:
        raise ValueError("Predictions do not match the manifest image order.")
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REVISION_DIR / "historical_manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file for this run.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.output.exists():
        parser.error("--output already exists. Choose a new path.")

    import PIL
    import torch
    import torchvision

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    if args.device == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    classes, rows = validation_inputs(manifest)
    checkpoints = manifest["checkpoints"]
    if Counter(row["model"] for row in checkpoints) != Counter(HISTORICAL_HITS.keys()):
        raise ValueError("The manifest must identify the six expected checkpoints exactly once.")

    images = prepare_images(rows)
    results = {
        "population": "historical_selection_validation",
        "independent_test": False,
        "class_map_status": manifest["class_map"]["status"],
        "manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "evaluator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "class_order": classes,
        "runtime": {
            "python_executable": sys.executable,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__,
            "device": args.device,
            "hardware": torch.cuda.get_device_name() if args.device == "cuda" else platform.processor(),
            "batch_size": args.batch_size,
            "torch_cpu_threads": torch.get_num_threads(),
        },
        "models": [],
    }
    for checkpoint in checkpoints:
        name = checkpoint["model"]
        print(f"Evaluating {name} ({len(rows)} images)", flush=True)
        predictions = evaluate_checkpoint(checkpoint, images, rows, classes, args.batch_size, args.device)
        metrics = classification_metrics(predictions, classes, manifest["evaluation"]["validation_support"])
        expected_hits = HISTORICAL_HITS[name]
        results["models"].append({
            "model": name,
            "checkpoint": checkpoint,
            "historical_reference_correct": expected_hits,
            "difference_from_historical_correct": metrics["correct"] - expected_hits,
            "metrics": metrics,
            "predictions": predictions,
        })
        print(f"{name}: {metrics['correct']}/{len(rows)} (historical reference: {expected_hits})", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Results: {args.output}", flush=True)


if __name__ == "__main__":
    main()
