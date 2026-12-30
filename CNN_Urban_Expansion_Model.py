"""Dubai Urban Expansion Consistency Check (ResNet-18 Tile Classifier).

Slices a 4-band GeoTIFF (RGB + binary built-up label mask) into spatial tiles,
splits them using spatial-block grouping to avoid adjacent-tile leakage,
fine-tunes a ResNet-18 classifier with isolated train/validation transforms,
and reports accuracy, precision, recall, F1, IoU, and PR-AUC.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path
from typing import Callable, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm

_TILE_COORD_RE = re.compile(r"tile_r(\d+)_c(\d+)\.png$")


def tile_geotiff(
    input_tif: str | Path,
    output_dir: str | Path = "dataset",
    tile_size: int = 64,
    built_threshold: float = 0.1,
    clean_output: bool = True,
) -> pd.DataFrame:
    """Slice a 4-band GeoTIFF (B1-B3 RGB, B4 built mask) into PNG chips."""
    input_path = Path(input_tif)
    out_path = Path(output_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input GeoTIFF not found: {input_path}")

    if clean_output and out_path.exists():
        shutil.rmtree(out_path)

    (out_path / "built").mkdir(parents=True, exist_ok=True)
    (out_path / "not_built").mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    with rasterio.open(input_path) as src:
        img = src.read()
        if img.shape[0] < 4:
            raise ValueError(
                f"Expected at least 4 bands (RGB + label), got {img.shape[0]}"
            )

        rgb = np.clip(img[:3, :, :] * 255.0, 0, 255).astype(np.uint8)
        labels = img[3, :, :]

        rows = img.shape[1] // tile_size
        cols = img.shape[2] // tile_size

        for r in range(rows):
            for c in range(cols):
                r1, r2 = r * tile_size, (r + 1) * tile_size
                c1, c2 = c * tile_size, (c + 1) * tile_size

                label_chip = labels[r1:r2, c1:c2]
                rgb_chip = rgb[:, r1:r2, c1:c2]

                if (
                    label_chip.size == 0
                    or (
                        np.max(label_chip) == 0
                        and np.min(label_chip) == 0
                        and np.mean(rgb_chip) == 0
                    )
                ):
                    continue

                is_built = float(np.mean(label_chip)) > built_threshold
                category = "built" if is_built else "not_built"
                label = 1 if is_built else 0

                tile_img = np.moveaxis(rgb_chip, 0, -1)
                tile_bgr = cv2.cvtColor(tile_img, cv2.COLOR_RGB2BGR)

                tile_file = out_path / category / f"tile_r{r}_c{c}.png"
                cv2.imwrite(str(tile_file), tile_bgr)
                records.append(
                    {
                        "filename": str(tile_file),
                        "label": label,
                        "row_idx": r,
                        "col_idx": c,
                    }
                )

    return pd.DataFrame(records)


def load_tiles_dataframe(output_dir: str | Path) -> pd.DataFrame:
    """Build a metadata DataFrame from an existing built/not_built tile directory."""
    out_path = Path(output_dir)
    records: list[dict[str, object]] = []
    fallback_idx = 0

    for category in ("built", "not_built"):
        label = 1 if category == "built" else 0
        folder = out_path / category
        if not folder.exists():
            continue
        for file_path in sorted(folder.iterdir()):
            if file_path.suffix.lower() != ".png":
                continue
            match = _TILE_COORD_RE.search(file_path.name)
            if match:
                row_idx, col_idx = int(match.group(1)), int(match.group(2))
            else:
                row_idx, col_idx = fallback_idx, 0
                fallback_idx += 1
            records.append(
                {
                    "filename": str(file_path),
                    "label": label,
                    "row_idx": row_idx,
                    "col_idx": col_idx,
                }
            )

    return pd.DataFrame(records)


class UrbanTileDataset(Dataset):
    """PyTorch Dataset for built vs. not-built satellite image chips."""

    def __init__(
        self,
        tiles_df: pd.DataFrame,
        transform: Optional[Callable] = None,
    ) -> None:
        self.tiles_df = tiles_df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.tiles_df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor | Image.Image, int]:
        img_path = self.tiles_df.loc[idx, "filename"]
        image = Image.open(img_path).convert("RGB")
        label = int(self.tiles_df.loc[idx, "label"])

        if self.transform is not None:
            image = self.transform(image)

        return image, label


class TransformedSubset(Dataset):
    """Wraps a dataset subset with an isolated transform (never mutating base dataset)."""

    def __init__(
        self,
        dataset: Dataset,
        indices: list[int] | np.ndarray,
        transform: Optional[Callable] = None,
    ) -> None:
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        image, label = self.dataset[self.indices[idx]]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def get_transforms(image_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Return separate training (augmented) and validation (deterministic) transforms."""
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )

    return train_transform, val_transform


def spatial_block_split(
    tiles_df: pd.DataFrame,
    val_fraction: float = 0.2,
    block_size: int = 4,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split tiles into train/val using spatial blocks to prevent adjacent-tile leakage.

    Adjacent tiles falling inside the same ``block_size x block_size`` tile grid
    cell share a ``block_id`` and are kept together in either train or validation.
    """
    if len(tiles_df) < 2:
        raise ValueError("Need at least 2 tiles to create a train/validation split.")

    df = tiles_df.copy().reset_index(drop=True)
    has_coords = "row_idx" in df.columns and "col_idx" in df.columns

    if has_coords:
        block_r = df["row_idx"].astype(int) // max(1, block_size)
        block_c = df["col_idx"].astype(int) // max(1, block_size)
        df["block_id"] = block_r.astype(str) + "_" + block_c.astype(str)
    else:
        df["block_id"] = df.index.astype(str)

    unique_blocks = df["block_id"].nunique()
    unique_classes = df["label"].nunique()
    n_splits = max(2, int(round(1.0 / val_fraction)))

    if unique_blocks >= n_splits and unique_classes >= 2:
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        # Pick the fold whose validation fraction is closest to val_fraction
        # while retaining both classes if possible.
        best_split = None
        best_score = float("inf")
        y = df["label"].to_numpy()
        groups = df["block_id"].to_numpy()
        for train_idx, val_idx in splitter.split(df, y, groups):
            frac_diff = abs(len(val_idx) / len(df) - val_fraction)
            val_classes = df.iloc[val_idx]["label"].nunique()
            penalty = 0.0 if val_classes == unique_classes else 10.0
            score = penalty + frac_diff
            if score < best_score:
                best_score = score
                best_split = (train_idx, val_idx)
        train_idx, val_idx = best_split
        return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(
            drop=True
        )

    if unique_blocks >= 2:
        rng = np.random.default_rng(seed)
        blocks = np.array(df["block_id"].unique(), dtype=object).copy()
        rng.shuffle(blocks)
        n_val_blocks = max(1, int(round(len(blocks) * val_fraction)))
        val_blocks = set(blocks[:n_val_blocks])
        val_mask = df["block_id"].isin(val_blocks)
        return df[~val_mask].reset_index(drop=True), df[val_mask].reset_index(
            drop=True
        )

    stratify_col = df["label"] if unique_classes >= 2 else None
    train_df, val_df = train_test_split(
        df, test_size=val_fraction, random_state=seed, stratify=stratify_col
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def build_train_val_datasets(
    tiles_df: pd.DataFrame,
    val_fraction: float = 0.2,
    block_size: int = 4,
    seed: int = 42,
    image_size: int = 224,
) -> tuple[UrbanTileDataset, UrbanTileDataset]:
    """Create independent train and validation datasets with isolated transforms."""
    train_df, val_df = spatial_block_split(
        tiles_df, val_fraction=val_fraction, block_size=block_size, seed=seed
    )
    train_transform, val_transform = get_transforms(image_size=image_size)
    train_dataset = UrbanTileDataset(train_df, transform=train_transform)
    val_dataset = UrbanTileDataset(val_df, transform=val_transform)
    return train_dataset, val_dataset


def build_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Instantiate a ResNet-18 classifier with a 2-class linear head."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    y_prob: Optional[np.ndarray | list[float]] = None,
) -> dict[str, float]:
    """Compute accuracy, precision, recall, F1, IoU (Jaccard), and PR-AUC."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "iou": float(jaccard_score(y_true_arr, y_pred_arr, zero_division=0)),
    }

    if y_prob is not None:
        y_prob_arr = np.asarray(y_prob, dtype=float)
        if np.unique(y_true_arr).size > 1:
            metrics["pr_auc"] = float(average_precision_score(y_true_arr, y_prob_arr))
        else:
            metrics["pr_auc"] = float("nan")
    else:
        metrics["pr_auc"] = float("nan")

    return metrics


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return (average_loss, accuracy_pct)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc="Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        pbar.set_postfix(
            {"loss": f"{loss.item():.4f}", "acc": f"{100 * correct / total:.2f}%"}
        )

    return running_loss / max(1, len(dataloader)), 100.0 * correct / max(1, total)


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, float], list[int], list[float], list[int]]:
    """Evaluate model on validation dataloader and compute full metrics."""
    model.eval()
    running_loss = 0.0
    all_preds: list[int] = []
    all_probs: list[float] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)[:, 1]
            _, predicted = torch.max(outputs.data, 1)

            all_preds.extend(predicted.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    metrics = compute_classification_metrics(all_labels, all_preds, all_probs)
    return (
        running_loss / max(1, len(dataloader)),
        metrics,
        all_preds,
        all_probs,
        all_labels,
    )


def plot_training_results(
    history: dict[str, list[float]],
    val_labels: list[int],
    val_preds: list[int],
    save_path: str | Path | None = None,
) -> None:
    """Plot training/validation accuracy curves and confusion matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history["train_acc"], label="Train Acc")
    axes[0].plot(history["val_acc"], label="Val Acc")
    axes[0].set_title("CNN Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()

    cm = confusion_matrix(val_labels, val_preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_title("Confusion Matrix")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate ResNet-18 consistency classifier on urban tiles."
    )
    parser.add_argument(
        "--tif",
        type=Path,
        default=None,
        help="Path to 4-band GeoTIFF (B1-B3 RGB, B4 built mask) to slice into tiles.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset"),
        help="Directory containing (or to store) built/not_built PNG tiles.",
    )
    parser.add_argument("--tile-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("outputs/CNN_model/CNN_Graph.png"),
        help="Output path for training curves and confusion matrix PNG.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> dict[str, float]:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.tif is not None:
        tiles_df = tile_geotiff(
            args.tif, output_dir=args.output_dir, tile_size=args.tile_size
        )
    else:
        tiles_df = load_tiles_dataframe(args.output_dir)

    if tiles_df.empty:
        raise RuntimeError(
            f"No tiles found in {args.output_dir}. Provide --tif <path_to_geotiff> to generate tiles."
        )

    train_dataset, val_dataset = build_train_val_datasets(
        tiles_df,
        val_fraction=args.val_fraction,
        block_size=args.block_size,
        seed=args.seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=2, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    final_metrics: dict[str, float] = {}
    val_preds: list[int] = []
    val_labels: list[int] = []

    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, metrics, val_preds, _, val_labels = validate(
            model, val_loader, criterion, device
        )
        val_acc_pct = 100.0 * metrics["accuracy"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc_pct)
        final_metrics = metrics

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc_pct:.2f}% | "
            f"F1: {metrics['f1']:.4f} | IoU: {metrics['iou']:.4f} | "
            f"PR-AUC: {metrics['pr_auc']:.4f}"
        )

    if args.plot_path is not None and val_labels:
        args.plot_path.parent.mkdir(parents=True, exist_ok=True)
        plot_training_results(history, val_labels, val_preds, save_path=args.plot_path)

    return final_metrics


if __name__ == "__main__":
    main()
