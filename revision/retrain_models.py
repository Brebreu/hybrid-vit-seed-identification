"""Architectures and ImageNet initialization for the between-date experiment."""

from hashlib import file_digest
from pathlib import Path
from urllib.parse import urlsplit

import torch
from torch import nn
from torchvision import models

from evaluate_historical import historical_models


CONDITIONS = (
    ("hybrid_aug", "Hybrid ViT", "hybrid", True, False),
    ("resnet50", "ResNet50", "resnet50", True, False),
    ("vgg19", "VGG19", "vgg19", True, False),
    ("hybrid_no_aug", "Hybrid ViT without augmentation", "hybrid", False, False),
    ("vit_b16", "ViT-B/16", "vit_b16", True, False),
    ("vgg16", "VGG16", "vgg16", True, False),
    ("convnext_t", "ConvNeXt-Tiny", "convnext_t", True, True),
    ("swin_t", "Swin-T", "swin_t", True, True),
    ("hybrid_pool", "Hybrid CNN + projected mean pool", "hybrid_pool", True, False),
    ("hybrid_uniform", "Hybrid with uniform token mixing", "hybrid_uniform", True, False),
)

WEIGHTS = {
    "resnet50": models.ResNet50_Weights.IMAGENET1K_V1,
    "vgg19": models.VGG19_Weights.IMAGENET1K_V1,
    "vgg16": models.VGG16_Weights.IMAGENET1K_V1,
    "vit_b16": models.ViT_B_16_Weights.IMAGENET1K_V1,
    "convnext_t": models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
    "swin_t": models.Swin_T_Weights.IMAGENET1K_V1,
}


def weights_for(family):
    return WEIGHTS["resnet50" if family.startswith("hybrid") else family]


def find_initialization(family, local_weights):
    weights = weights_for(family)
    name = Path(urlsplit(weights.url).path).name
    required_prefix = name.rsplit("-", 1)[1].split(".")[0]
    for folder in (local_weights, Path(torch.hub.get_dir()) / "checkpoints"):
        path = folder / name
        if path.is_file():
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            if digest.startswith(required_prefix):
                return {
                    "url": weights.url,
                    "path": str(path.resolve()),
                    "sha256": digest,
                    "weights": weights.name,
                }
            raise ValueError(f"ImageNet weight hash mismatch: {path}")
    return None


class ProjectedPool(nn.Module):
    """CNN and the hybrid's projection and head, with spatial mean pooling."""

    def __init__(self, hybrid):
        super().__init__()
        self.cnn = hybrid.cnn
        self.cnn.avgpool = nn.Identity()
        self.patch_to_embedding = hybrid.patch_to_embedding
        self.mlp_head = hybrid.mlp_head

    def forward(self, images):
        features = self.cnn(images).reshape(images.shape[0], 2048, 49).transpose(1, 2)
        return self.mlp_head(self.patch_to_embedding(features).mean(dim=1))


class UniformMixingBlock(nn.Module):
    """Preserve global token mixing, with equal weights instead of learned attention."""

    def __init__(self, encoder_layer):
        super().__init__()
        self.linear1 = encoder_layer.linear1
        self.linear2 = encoder_layer.linear2
        self.dropout = encoder_layer.dropout
        self.dropout1 = encoder_layer.dropout1
        self.dropout2 = encoder_layer.dropout2
        self.norm1 = encoder_layer.norm1
        self.norm2 = encoder_layer.norm2
        self.activation = encoder_layer.activation

    def forward(self, x):
        x = self.norm1(x + self.dropout1(x.mean(dim=1, keepdim=True)))
        update = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.norm2(x + self.dropout2(update))


def build_model(family, num_classes, initialization=None):
    if family.startswith("hybrid"):
        hybrid = historical_models("Hybrid ViT", num_classes)
        if initialization:
            state = torch.load(initialization, map_location="cpu", weights_only=True)
            hybrid.cnn.load_state_dict({k: v for k, v in state.items() if not k.startswith("fc.")})
        if family == "hybrid_pool":
            return ProjectedPool(hybrid)
        if family == "hybrid_uniform":
            hybrid.transformer = nn.Sequential(*[
                UniformMixingBlock(layer) for layer in hybrid.transformer.layers
            ])
        return hybrid

    constructors = {
        "resnet50": models.resnet50, "vgg19": models.vgg19, "vgg16": models.vgg16,
        "vit_b16": models.vit_b_16, "swin_t": models.swin_t, "convnext_t": models.convnext_tiny,
    }
    kwargs = {"init_weights": False} if family.startswith("vgg") else {}
    model = constructors[family](weights=None, **kwargs)
    if initialization:
        model.load_state_dict(torch.load(initialization, map_location="cpu", weights_only=True))
    if family == "resnet50":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif family == "vit_b16":
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    elif family == "swin_t":
        model.head = nn.Linear(model.head.in_features, num_classes)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        if family.startswith("vgg"):
            model.avgpool = nn.Identity()
    return model
