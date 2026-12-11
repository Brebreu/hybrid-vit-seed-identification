"""One resumable fit per condition, with evaluation sealed until training ends."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from hashlib import file_digest, sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import PIL
from PIL import Image
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from evaluate_historical import classification_metrics, validation_inputs
from retrain_models import CONDITIONS, build_model, find_initialization


REVISION = Path(__file__).resolve().parent
MANIFEST = REVISION / "historical_manifest.json"
SETTINGS = {
    "seed": 42,
    "max_epochs": 30,
    "patience": 5,
    "micro_batch": 8,
    "update_batch": 32,
    "eval_batch": 32,
    "learning_rate": 0.0001,
    "optimizer": "Adam",
    "training_precision": "CUDA bfloat16 autocast with FP32 weights",
    "evaluation_precision": "FP32",
    "selection": "highest internal macro-F1, then lowest internal cross-entropy, then earliest epoch",
    "augmentation": {
        "horizontal_flip_probability": 0.5,
        "vertical_flip_probability": 0.5,
        "rotation_degrees": 30,
        "rotation_probability": 0.5,
        "rotation_fill": [255, 255, 255],
        "crop_area_scale": [0.8, 1.0],
        "crop_aspect_ratio": [0.75, 1.3333333333333333],
    },
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def save_torch(path, value):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


@contextmanager
def run_lock(path):
    """OS-held lock releases on exit, including an interrupted process."""
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def split_images(manifest):
    classes, external = validation_inputs(manifest)
    if any(row["capture_datetime_exif"][:10] != "2021:06:02" for row in external):
        raise ValueError("The reserved set must consist exclusively of 02/06/2021 photos.")
    grouped = defaultdict(list)
    for row in manifest["images"]:
        if row["role"] == "training":
            if row["capture_datetime_exif"][:10] != "2021:06:01":
                raise ValueError("Internal selection can only use 01/06/2021 photos.")
            grouped[row["species"]].append(row)
    train, internal = [], []
    for index, species in enumerate(classes):
        rows = sorted(grouped[species], key=lambda row: (row["capture_datetime_exif"], row["id"]))
        if any(row["historical_index_candidate"] != index for row in rows):
            raise ValueError(f"Inconsistent label mapping in training for {species}.")
        count = round(len(rows) * 0.20)
        train.extend(rows[:-count])
        internal.extend(rows[-count:])
    if (len(train), len(internal), len(external)) != (620, 155, 208):
        raise ValueError("Unexpected partition sizes.")
    for key in ("id", "sha256", "original_path"):
        if len({row[key] for row in train + internal + external}) != 983:
            raise ValueError(f"Overlap between partitions or duplicate {key}.")
    for rows in (train, internal, external):
        if {row["species"] for row in rows} != set(classes):
            raise ValueError("A partition is missing one or more species.")
    return classes, {"training": train, "internal_validation": internal, "heldout_date": external}


def runtime_description():
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "torch": str(torch.__version__),
        "torchvision": torchvision.__version__,
        "pillow": PIL.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "hardware": torch.cuda.get_device_name(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }


def assemble_protocol(classes, splits, prior=None):
    configurations, omissions = [], []
    existing = {c["id"]: c["initialization"] for c in prior["conditions"]} if prior else None
    for key, label, family, augmentation, optional in CONDITIONS:
        if existing is not None and key not in existing:
            continue
        source = find_initialization(family, REVISION / "pretrained")
        if source is None:
            if not optional or existing is not None:
                raise FileNotFoundError(f"ImageNet initialization unavailable for {family}.")
            omissions.append({"id": key, "reason": "official ImageNet initialization unavailable"})
            continue
        configurations.append({
            "id": key, "label": label, "family": family,
            "augmentation": augmentation, "initialization": source,
        })
    return {
        "schema_version": 1,
        "manifest_sha256": digest(MANIFEST),
        "code_sha256": {
            name: digest(REVISION / name)
            for name in ("run_retraining.py", "retrain_models.py", "evaluate_historical.py")
        },
        "settings": SETTINGS,
        "runtime": runtime_description(),
        "classes": classes,
        "conditions": configurations,
        "omissions": prior["omissions"] if prior else omissions,
        "partition_rule": "Latest 20% of June 1 captures within each species for internal validation; all June 2 captures reserved.",
        "partitions": {
            name: {
                "ids": [row["id"] for row in rows],
                "class_support": dict(Counter(row["species"] for row in rows)),
            } for name, rows in splits.items()
        },
        "heldout_scope": "retrospective between-date evaluation; previously used in historical runs; physical lot independence unknown",
    }


class PhotoDataset(Dataset):
    def __init__(self, rows, augment=False):
        self.rows = rows
        images = []
        for row in rows:
            source = Path(row["path"]).read_bytes()
            if sha256(source).hexdigest() != row["sha256"]:
                raise ValueError(f"Image integrity failure: {row['id']}")
            with Image.open(BytesIO(source)) as image:
                if image.size != (224, 224):
                    raise ValueError(f"Unexpected source size: {row['id']}")
                images.append(image.convert("RGB"))
        self.images = images
        settings = SETTINGS["augmentation"]
        steps = []
        if augment:
            steps = [
                transforms.RandomHorizontalFlip(settings["horizontal_flip_probability"]),
                transforms.RandomVerticalFlip(settings["vertical_flip_probability"]),
                transforms.RandomApply([
                    transforms.RandomRotation(settings["rotation_degrees"], fill=tuple(settings["rotation_fill"]))
                ], p=settings["rotation_probability"]),
                transforms.RandomResizedCrop(
                    224, scale=tuple(settings["crop_area_scale"]),
                    ratio=tuple(settings["crop_aspect_ratio"]), antialias=True,
                ),
            ]
        self.transform = transforms.Compose(steps + [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.transform(self.images[index]), self.rows[index]["historical_index_candidate"]


def data_loader(dataset, train_seed=None):
    training = train_seed is not None
    return DataLoader(
        dataset, batch_size=SETTINGS["micro_batch"] if training else SETTINGS["eval_batch"],
        shuffle=training, num_workers=0, pin_memory=True,
        generator=torch.Generator().manual_seed(train_seed) if training else None,
    )


def training_epoch(model, loader, optimizer):
    model.train()
    training_images = len(loader.dataset)
    micro_batch = SETTINGS["micro_batch"]
    update_batch = SETTINGS["update_batch"]
    steps_per_update = update_batch // micro_batch
    criterion = nn.CrossEntropyLoss(reduction="sum")
    optimizer.zero_grad(set_to_none=True)
    loss_sum = correct = 0.0
    for step, (images, targets) in enumerate(loader):
        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)
        cycle_start = step // steps_per_update * update_batch
        cycle_size = min(update_batch, training_images - cycle_start)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images)
            loss = criterion(logits, targets)
        (loss / cycle_size).backward()
        if (step + 1) % steps_per_update == 0 or step + 1 == len(loader):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        loss_sum += loss.item()
        correct += (logits.argmax(dim=1) == targets).sum().item()
    if not math.isfinite(loss_sum):
        raise FloatingPointError("Non-finite training loss.")
    return loss_sum / training_images, correct / training_images


def score(model, loader, classes):
    model.eval()
    predictions = []
    total_loss = 0.0
    rows = loader.dataset.rows
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.inference_mode():
        for images, targets in loader:
            logits = model(images.cuda(non_blocking=True)).cpu()
            if logits.shape != (len(targets), len(classes)) or not torch.isfinite(logits).all():
                raise FloatingPointError("Invalid evaluation logits.")
            total_loss += criterion(logits, targets).item()
            for label, predicted, values in zip(targets.tolist(), logits.argmax(1).tolist(), logits.tolist()):
                row = rows[len(predictions)]
                if label != row["historical_index_candidate"]:
                    raise ValueError(f"Evaluation order mismatch at {row['id']}.")
                predictions.append({
                    "id": row["id"], "image_sha256": row["sha256"], "true_index": label,
                    "true_species": classes[label], "predicted_index": predicted,
                    "predicted_species": classes[predicted], "logits": values,
                })
    support = Counter(row["species"] for row in rows)
    metrics = classification_metrics(predictions, classes, dict(support))
    metrics["loss"] = total_loss / len(rows)
    return metrics, predictions


def fit_condition(config, target, train, internal, classes):
    target.mkdir(exist_ok=True)
    last_path = target / "latest_resume.pth"
    best_path = target / "best_model.pth"
    seed = SETTINGS["seed"]
    torch.manual_seed(seed)
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["completed"]:
            print(f"Already trained: {config['label']}", flush=True)
            return state["history"]
    else:
        state = None
    model = build_model(
        config["family"], len(classes), None if state else config["initialization"]["path"],
    ).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS["learning_rate"], foreach=False)
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_key = tuple(state["best_key"])
        best_epoch = state["best_epoch"]
        stale = state["stale"]
        del state
    else:
        history = []
        best_key = (-1.0, -1e12)
        best_epoch = 0
        stale = 0
    for epoch in range(len(history) + 1, SETTINGS["max_epochs"] + 1):
        torch.manual_seed(seed + epoch)
        started = perf_counter()
        train_loss, train_accuracy = training_epoch(model, data_loader(train, seed + epoch), optimizer)
        metrics, _ = score(model, internal, classes)
        candidate = (metrics["macro"]["f1"], -metrics["loss"])
        if candidate > best_key:
            best_key = candidate
            best_epoch = epoch
            stale = 0
            save_torch(best_path, {"model": model.state_dict(), "epoch": epoch, "condition": config["id"]})
        else:
            stale += 1
        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
            "internal_loss": metrics["loss"], "internal_accuracy": metrics["accuracy"],
            "internal_macro_f1": metrics["macro"]["f1"], "seconds": perf_counter() - started,
        })
        completed = stale >= SETTINGS["patience"] or epoch == SETTINGS["max_epochs"]
        save_torch(last_path, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
            "best_key": best_key, "best_epoch": best_epoch, "stale": stale, "completed": completed,
        })
        print(f"{config['id']} {epoch:02d}: internal macro-F1={candidate[0]:.4f}; best={best_epoch:02d}; "
              f"{history[-1]['seconds']:.1f}s", flush=True)
        if completed:
            break
    return history


def preflight(protocol):
    for config in protocol["conditions"]:
        model = build_model(config["family"], 10, config["initialization"]["path"]).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS["learning_rate"], foreach=False)
        images = torch.zeros((SETTINGS["micro_batch"], 3, 224, 224), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, torch.zeros(len(images), device="cuda", dtype=torch.long))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        del loss, logits
        model.eval()
        evaluation_images = torch.zeros((SETTINGS["eval_batch"], 3, 224, 224), device="cuda")
        with torch.inference_mode():
            logits = model(evaluation_images)
            if logits.shape != (len(evaluation_images), 10) or not torch.isfinite(logits).all():
                raise ValueError(f"Synthetic preflight failed for {config['id']}.")
        del model, optimizer, images, evaluation_images, logits
        torch.cuda.empty_cache()
        print(f"Synthetic preflight passed: {config['label']}", flush=True)


def configure_torch():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The frozen configuration requires CUDA with BF16 support.")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    configure_torch()
    run_dir = args.run_dir.resolve()
    classes, splits = split_images(read_json(MANIFEST))
    protocol_path = run_dir / "protocol.json"
    prior = read_json(protocol_path) if protocol_path.exists() else None
    protocol = assemble_protocol(classes, splits, prior)
    if prior is not None and prior != protocol:
        raise ValueError("Frozen protocol, code, weights or runtime changed. Run cannot be resumed.")
    if args.preflight:
        for rows in splits.values():
            for row in rows:
                if digest(Path(row["path"])) != row["sha256"]:
                    raise ValueError(f"Input file hash mismatch: {row['id']}")
        preflight(protocol)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(run_dir / "run.lock"):
        if not protocol_path.exists():
            write_json(protocol_path, protocol)
        elif read_json(protocol_path) != protocol:
            raise ValueError("Another process froze a different protocol.")
        sealed_path = run_dir / "selection_sealed.json"
        if not sealed_path.exists():
            train_default = PhotoDataset(splits["training"])
            train_aug = PhotoDataset(splits["training"], augment=True)
            internal = data_loader(PhotoDataset(splits["internal_validation"]))
            selected = {}
            for config in protocol["conditions"]:
                target = run_dir / config["id"]
                train = train_aug if config["augmentation"] else train_default
                print(f"Training {config['label']}", flush=True)
                history = fit_condition(config, target, train, internal, classes)
                write_json(target / "history.json", history)
                checkpoint = target / "best_model.pth"
                selected[config["id"]] = digest(checkpoint)
                torch.cuda.empty_cache()
            write_json(sealed_path, selected)
        print("All checkpoints selected. Opening the held-out date.", flush=True)
        from retrain_outputs import generate_results
        generate_results(run_dir, protocol, splits["heldout_date"], read_json(sealed_path))


if __name__ == "__main__":
    main()
