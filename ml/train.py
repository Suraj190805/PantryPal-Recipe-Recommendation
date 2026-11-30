"""
PantryPal — Model Training, Calibration, Grad-CAM & ONNX Export
===============================================================

Implements the PRD's recommended ML lifecycle:
1. Two-stage transfer learning (frozen backbone -> fine-tuned backbone)
2. Realism augmentations (blur, brightness/contrast jitter, rotation, occlusion)
3. Temperature scaling fitted on validation logits
4. Calibration & robustness metrics: ECE and coverage-accuracy curve
5. Grad-CAM visual attribution maps
6. ONNX export for fast CPU deployment
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import config
from ml.model import IngredientClassifier


def build_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Data augmentation pipeline targeting phone-camera domain shift."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.25, hue=0.05
            ),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.25
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ]
    )


def build_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Deterministic validation/test transform pipeline."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


class MultiLabelFolderDataset(Dataset):
    """Simple folder-based dataset yielding multi-hot target vectors.

    Expects ``root/<class_name>/*.jpg`` where ``class_name`` is in
    ``model.all_classes``. Each image maps to a multi-hot vector so it
    interoperates cleanly with ``BCEWithLogitsLoss``.
    """

    def __init__(
        self,
        root: str | Path,
        classes: list[str],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.root = Path(root)
        self.classes = classes
        self.class_to_idx = {name: idx for idx, name in enumerate(classes)}
        self.transform = transform or build_eval_transforms()
        self.samples: list[tuple[Path, int]] = []
        self.class_counts: Counter[int] = Counter()

        valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
        for cls_name, idx in self.class_to_idx.items():
            cls_dir = self.root / cls_name
            if not cls_dir.is_dir():
                cls_dir = self.root / cls_name.replace("/", "__")
            if not cls_dir.is_dir():
                continue
            for path in sorted(cls_dir.iterdir()):
                if path.suffix.lower() in valid_exts:
                    self.samples.append((path, idx))
                    self.class_counts[idx] += 1

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, cls_idx = self.samples[index]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        tensor = self.transform(rgb)
        target = torch.zeros(len(self.classes), dtype=torch.float32)
        target[cls_idx] = 1.0
        return tensor, target


def compute_ece(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE) over multi-label predictions."""
    flat_probs = probs.reshape(-1)
    flat_targets = targets.reshape(-1)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    total = len(flat_probs)
    if total == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (flat_probs >= low) & (flat_probs <= high)
        else:
            mask = (flat_probs >= low) & (flat_probs < high)
        count = int(mask.sum())
        if count == 0:
            continue
        avg_conf = float(flat_probs[mask].mean())
        avg_acc = float(flat_targets[mask].mean())
        ece += (count / total) * abs(avg_acc - avg_conf)
    return float(ece)


def coverage_accuracy_curve(
    probs: np.ndarray,
    targets: np.ndarray,
    thresholds: list[float] | None = None,
) -> list[dict[str, float]]:
    """Evaluate precision/accuracy vs coverage as low-confidence items are rejected."""
    if thresholds is None:
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    max_probs = probs.max(axis=1)
    pred_cls = probs.argmax(axis=1)
    true_cls = targets.argmax(axis=1)

    curve: list[dict[str, float]] = []
    n = len(max_probs)
    for t in thresholds:
        accepted = max_probs >= t
        coverage = float(accepted.mean()) if n > 0 else 0.0
        acc = float((pred_cls[accepted] == true_cls[accepted]).mean()) if accepted.any() else 0.0
        curve.append(
            {
                "threshold": round(float(t), 2),
                "coverage": round(coverage, 4),
                "accuracy": round(acc, 4),
            }
        )
    return curve


def calibrate_temperature(
    model: IngredientClassifier,
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Fit post-hoc temperature scaling on validation logits using L-BFGS."""
    model.eval()
    logits_list: list[torch.Tensor] = []
    targets_list: list[torch.Tensor] = []

    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)
            logits_list.append(model.forward_logits(images).cpu())
            targets_list.append(targets.cpu())

    all_logits = torch.cat(logits_list, dim=0)
    all_targets = torch.cat(targets_list, dim=0)

    before_probs = torch.softmax(all_logits, dim=-1).numpy()
    ece_before = compute_ece(before_probs, all_targets.numpy())

    target_indices = all_targets.argmax(dim=-1)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([model.log_temperature], lr=0.05, max_iter=50)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = criterion(all_logits / model.temperature.cpu(), target_indices)
        loss.backward()
        return loss

    optimizer.step(_closure)

    after_probs = torch.softmax(all_logits / model.temperature.detach().cpu(), dim=-1).numpy()
    ece_after = compute_ece(after_probs, all_targets.numpy())

    pred_top1 = after_probs.argmax(axis=1)
    true_idx = target_indices.numpy()
    top1_acc = float((pred_top1 == true_idx).mean())
    top3_idx = np.argsort(after_probs, axis=1)[:, -3:]
    top3_acc = float(np.mean([t in row for t, row in zip(true_idx, top3_idx)]))
    cov_curve = coverage_accuracy_curve(after_probs, all_targets.numpy())

    return {
        "temperature": round(float(model.temperature.item()), 4),
        "ece_before": round(ece_before, 5),
        "ece_after": round(ece_after, 5),
        "top1_accuracy": round(top1_acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "coverage_accuracy_curve": cov_curve,
    }


class GradCAM:
    """Minimal Grad-CAM explainer for ``IngredientClassifier``."""

    def __init__(self, model: IngredientClassifier) -> None:
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None

        target_layer = model.features[-1]
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(
        self, _module: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]
    ) -> None:
        self._gradients = grad_out[0].detach()

    def generate(self, image_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Return a normalized ``(H, W)`` heatmap in ``[0, 1]`` for ``class_idx``."""
        self.model.eval()
        self.model.zero_grad()

        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)

        logits = self.model(image_tensor)
        score = logits[0, class_idx]
        score.backward()

        assert self._activations is not None and self._gradients is not None
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(
            cam, size=image_tensor.shape[2:], mode="bilinear", align_corners=False
        )
        heatmap = cam[0, 0].cpu().numpy()
        max_val = float(heatmap.max())
        if max_val > 1e-8:
            heatmap = heatmap / max_val
        return heatmap

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def export_to_onnx(
    model: IngredientClassifier,
    output_path: str | Path = config.MODEL_PATH,
    opset_version: int = 17,
) -> Path:
    """Export the calibrated model to ONNX format for CPU inference."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.randn(1, 3, 224, 224)

    torch.onnx.export(
        model.cpu(),
        dummy,
        str(out),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    return out


def train(
    data_dir: Path,
    *,
    backbone: str = "mobilenet_v2",
    epochs_head: int = 5,
    epochs_finetune: int = 10,
    batch_size: int = 32,
    lr_head: float = 1e-3,
    lr_finetune: float = 1e-4,
    checkpoint_path: Path = config.BASE_DIR / "models" / "best_model.pt",
    onnx_path: Path = config.MODEL_PATH,
) -> None:
    """Run two-phase transfer learning, calibration, and ONNX export."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IngredientClassifier(backbone=backbone, pretrained=True).to(device)

    train_ds = MultiLabelFolderDataset(
        data_dir / "train", model.all_classes, transform=build_train_transforms()
    )
    val_ds = MultiLabelFolderDataset(
        data_dir / "val", model.all_classes, transform=build_eval_transforms()
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(
            f"Expected non-empty 'train/' and 'val/' folders under {data_dir}."
        )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Smooth inverse-sqrt class weights prevent rare classes from being ignored
    weights = torch.ones(model.num_classes, dtype=torch.float32)
    for idx in range(model.num_classes):
        cnt = train_ds.class_counts.get(idx, 0)
        weights[idx] = (1.0 / max(cnt, 1)) ** 0.35 if cnt > 0 else 0.0
    if weights.sum() > 0:
        weights = weights / weights[weights > 0].mean()
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.05)

    best_val_loss = float("inf")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    trained_classes = [
        model.all_classes[idx]
        for idx in range(model.num_classes)
        if train_ds.class_counts.get(idx, 0) > 0
    ]

    def _run_phase(num_epochs: int, lr: float, phase_name: str) -> None:
        nonlocal best_val_loss
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4
        )
        for epoch in range(1, num_epochs + 1):
            model.train()
            train_loss = 0.0
            for images, targets in train_loader:
                images = images.to(device)
                target_idx = targets.argmax(dim=-1).to(device)
                optimizer.zero_grad()
                loss = criterion(model.forward_logits(images), target_idx)
                loss.backward()
                optimizer.step()
                train_loss += float(loss.item()) * images.size(0)
            train_loss /= len(train_ds)

            model.eval()
            val_loss = 0.0
            correct = 0
            with torch.no_grad():
                for images, targets in val_loader:
                    images = images.to(device)
                    target_idx = targets.argmax(dim=-1).to(device)
                    logits = model.forward_logits(images)
                    loss = criterion(logits, target_idx)
                    val_loss += float(loss.item()) * images.size(0)
                    correct += int((logits.argmax(dim=-1) == target_idx).sum().item())
            val_loss /= len(val_ds)
            val_acc = correct / len(val_ds)

            print(
                f"[{phase_name}] Epoch {epoch}/{num_epochs} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "backbone": backbone,
                        "classes": model.ingredient_classes,
                        "trained_classes": trained_classes,
                    },
                    checkpoint_path,
                )

    model.freeze_backbone(True)
    _run_phase(epochs_head, lr_head, "Head")

    model.freeze_backbone(False)
    _run_phase(epochs_finetune, lr_finetune, "FineTune")

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    calib = calibrate_temperature(model, val_loader, device)
    print(f"Calibration summary: {calib}")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "backbone": backbone,
            "classes": model.ingredient_classes,
            "trained_classes": trained_classes,
            "calibration": calib,
        },
        checkpoint_path,
    )
    report_path = onnx_path.parent / "training_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "backbone": backbone,
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
                "trained_classes": trained_classes,
                **calib,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    exported = export_to_onnx(model, onnx_path)
    print(f"Exported ONNX model to {exported}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PantryPal ingredient classifier")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset root with train/ and val/")
    parser.add_argument("--backbone", choices=["mobilenet_v2", "efficientnet_b0"], default="mobilenet_v2")
    parser.add_argument("--epochs-head", type=int, default=5)
    parser.add_argument("--epochs-finetune", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        backbone=args.backbone,
        epochs_head=args.epochs_head,
        epochs_finetune=args.epochs_finetune,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
