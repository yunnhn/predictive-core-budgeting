"""Models (paper Section III-D): ResNet-18, MobileNetV2, optional DeiT-Tiny. No pretrained weights."""
import torch

from .data import N_CLASSES


def build_model(name: str, seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    if name == "resnet18":
        from torchvision.models import resnet18

        return resnet18(weights=None, num_classes=N_CLASSES)
    if name == "mobilenet_v2":
        from torchvision.models import mobilenet_v2

        return mobilenet_v2(weights=None, num_classes=N_CLASSES)
    if name == "deit_tiny":
        import timm  # optional dependency

        return timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=N_CLASSES)
    if name == "tiny_cnn":  # only for smoke tests
        return torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(), torch.nn.Linear(8, N_CLASSES))
    raise ValueError(f"unknown model {name}")


def build_optimizer(model, lr=1e-3):
    return torch.optim.Adam(model.parameters(), lr=lr)
