import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from rasterio.transform import from_origin
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import CNN_Urban_Expansion_Model as cnn


def test_all_python_files_parse_and_clean():
    py_files = [
        p
        for p in REPO_ROOT.rglob("*.py")
        if ".git" not in p.parts and ".venv" not in p.parts
    ]
    assert py_files, "Expected at least one Python file in repo"
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        ast.parse(text, filename=str(py_file))
        if "tests" not in py_file.relative_to(REPO_ROOT).parts:
            assert "!pip install" not in text, f"Found !pip install in {py_file}"
            assert "/Dubai_Full_Map" not in text, f"Found hardcoded GeoTIFF path in {py_file}"


def test_train_val_transforms_isolated(tmp_path: Path):
    rows = []
    for idx in range(20):
        r, c = divmod(idx, 5)
        label = 1 if (r + c) % 2 == 0 else 0
        img_path = tmp_path / f"tile_r{r}_c{c}.png"
        arr = np.full((64, 64, 3), 200 if label == 1 else 40, dtype=np.uint8)
        Image.fromarray(arr).save(img_path)
        rows.append({"filename": str(img_path), "label": label, "row_idx": r, "col_idx": c})

    tiles_df = pd.DataFrame(rows)
    train_ds, val_ds = cnn.build_train_val_datasets(tiles_df, val_fraction=0.25, block_size=2, seed=7)

    assert train_ds.transform is not val_ds.transform
    train_ops = [type(t).__name__ for t in train_ds.transform.transforms]
    val_ops = [type(t).__name__ for t in val_ds.transform.transforms]
    assert "RandomHorizontalFlip" in train_ops
    assert "RandomHorizontalFlip" not in val_ops

    # Validation transform must remain deterministic across repeated loads
    v1, _ = val_ds[0]
    v2, _ = val_ds[0]
    assert torch.allclose(v1, v2)


def test_transformed_subset_does_not_mutate_base_dataset(tmp_path: Path):
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), color=(120, 80, 40)).save(img_path)
    df = pd.DataFrame([{"filename": str(img_path), "label": 1, "row_idx": 0, "col_idx": 0}] * 4)
    base_ds = cnn.UrbanTileDataset(df, transform=None)
    train_t, val_t = cnn.get_transforms(image_size=32)

    sub_train = cnn.TransformedSubset(base_ds, [0, 1], transform=train_t)
    sub_val = cnn.TransformedSubset(base_ds, [2, 3], transform=val_t)

    assert base_ds.transform is None
    assert sub_train.transform is train_t
    assert sub_val.transform is val_t
    t_img, t_lbl = sub_train[0]
    v_img, v_lbl = sub_val[0]
    assert t_img.shape == (3, 32, 32)
    assert v_img.shape == (3, 32, 32)
    assert t_lbl == 1 and v_lbl == 1


def test_spatial_block_split_prevents_block_leakage():
    rows = []
    # 8x8 tile grid -> 16 blocks of size 2x2
    for r in range(8):
        for c in range(8):
            block_r, block_c = r // 2, c // 2
            label = 1 if (block_r + block_c) % 2 == 0 else 0
            rows.append(
                {
                    "filename": f"tile_r{r}_c{c}.png",
                    "label": label,
                    "row_idx": r,
                    "col_idx": c,
                }
            )
    tiles_df = pd.DataFrame(rows)
    train_df, val_df = cnn.spatial_block_split(tiles_df, val_fraction=0.25, block_size=2, seed=42)

    assert len(train_df) + len(val_df) == len(tiles_df)
    assert train_df["label"].nunique() == 2
    assert val_df["label"].nunique() == 2
    train_blocks = set(train_df["block_id"])
    val_blocks = set(val_df["block_id"])
    assert train_blocks.isdisjoint(val_blocks), "Spatial blocks leaked across train/val"


def test_spatial_block_split_two_block_single_class_fallback():
    rows = []
    # 2 blocks (2x2 tiles each), single class -> exercises the unique_blocks >= 2 fallback
    for r in range(2):
        for c in range(4):
            rows.append(
                {
                    "filename": f"tile_r{r}_c{c}.png",
                    "label": 1,
                    "row_idx": r,
                    "col_idx": c,
                }
            )
    tiles_df = pd.DataFrame(rows)
    train_df, val_df = cnn.spatial_block_split(tiles_df, val_fraction=0.5, block_size=2, seed=42)

    assert len(train_df) == 4
    assert len(val_df) == 4
    assert set(train_df["block_id"]).isdisjoint(set(val_df["block_id"]))


def test_compute_classification_metrics_values():
    y_true = [1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0]
    y_prob = [0.9, 0.4, 0.1, 0.6, 0.85, 0.2]

    metrics = cnn.compute_classification_metrics(y_true, y_pred, y_prob)
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["iou"] == pytest.approx(2 / 4)  # TP / (TP + FP + FN) = 2 / 4
    assert 0.5 < metrics["pr_auc"] <= 1.0


def test_synthetic_geotiff_end_to_end_pipeline(tmp_path: Path):
    # Create a 4-band synthetic GeoTIFF (128x128 -> 4x4 grid of 32x32 tiles)
    tif_path = tmp_path / "synthetic_dubai.tif"
    height, width = 128, 128
    data = np.zeros((4, height, width), dtype=np.float32)

    # Top half: built (bright RGB + label=1); bottom half: not built (darker RGB + label=0)
    data[0:3, :64, :] = 0.8
    data[3, :64, :] = 1.0
    data[0:3, 64:, :] = 0.2
    data[3, 64:, :] = 0.0

    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=4,
        dtype="float32",
        transform=from_origin(55.0, 25.2, 0.001, 0.001),
    ) as dst:
        dst.write(data)

    tiles_dir = tmp_path / "tiles"
    tiles_df = cnn.tile_geotiff(tif_path, output_dir=tiles_dir, tile_size=32)
    assert len(tiles_df) == 16
    assert set(tiles_df["label"]) == {0, 1}

    train_ds, val_ds = cnn.build_train_val_datasets(
        tiles_df, val_fraction=0.25, block_size=2, seed=42, image_size=64
    )
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)

    model = cnn.build_model(num_classes=2, pretrained=False)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    device = torch.device("cpu")
    loss, acc = cnn.train_epoch(model, train_loader, criterion, optimizer, device)
    assert loss >= 0.0
    assert 0.0 <= acc <= 100.0

    val_loss, metrics, preds, probs, labels = cnn.validate(model, val_loader, criterion, device)
    assert val_loss >= 0.0
    assert len(preds) == len(labels) == len(probs) == len(val_ds)
    for key in ("accuracy", "precision", "recall", "f1", "iou", "pr_auc"):
        assert key in metrics


def test_all_js_files_have_no_target_leakage():
    js_files = list(REPO_ROOT.rglob("*.js"))
    assert js_files, "Expected GEE JS files in repository"

    prop_names_re = re.compile(r"var\s+propNames\s*=\s*\[([^\]]+)\]")
    for js_file in js_files:
        text = js_file.read_text(encoding="utf-8")
        assert "built2018.neq(built2024)" not in text, (
            f"Target leakage pattern built2018.neq(built2024) found in {js_file}"
        )
        for match in prop_names_re.finditer(text):
            bands = match.group(1)
            for forbidden in ("end_lulc", "start_lulc", "transition"):
                assert forbidden not in bands, (
                    f"Leaky band {forbidden} found in propNames in {js_file}"
                )


def test_outputs_and_readme_arithmetic():
    png_path = REPO_ROOT / "outputs" / "maps" / "predicted_build_final.png"
    assert png_path.exists() and png_path.stat().st_size > 1000
    with Image.open(png_path) as img:
        img.verify()

    for rel_path in (
        "README.md",
        "outputs/GEE_Script/main.js",
        "outputs/GEE_Script/Readme.md",
    ):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "2,936" not in text and "2936" not in text, (
            f"Stale 2,936 arithmetic found in {rel_path}"
        )
        assert "2,554" in text, f"Expected corrected ~2,554 ha metric in {rel_path}"
