"""
=============================================================
  Pen Cap Detection — YOLOv8 Training Pipeline
  Author  : Thanushee D N
  Project : Industrial Anomaly Detection (Pen Cap State)
  Classes : 0 = uncapped (anomaly)  |  1 = capped (normal)
=============================================================
"""

import os
import sys
import shutil
import argparse
import yaml
from pathlib import Path
from collections import Counter

import torch
from sklearn.model_selection import train_test_split
from ultralytics import YOLO


# ─────────────────────────────────────────────
#  GLOBAL PATHS  (edit only these if needed)
# ─────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent
SOURCE_DIR  = str(BASE_DIR / "final_dataset")  # root folder that holds images/ + labels/
YOLO_DIR    = str(BASE_DIR / "yolo_dataset")   # split dataset will be written here
YAML_FILE   = str(BASE_DIR / "pen_data.yaml")  # YOLO data config
MODEL_BASE  = "yolov8s.pt"                     # base weights  (n → s for better accuracy)
PROJECT_DIR = str(BASE_DIR / "runs" / "detect" / "pen_cap")  # where YOLO saves experiment results
RUN_NAME    = "pen_cap_model"                  # subfolder name inside PROJECT_DIR

# Class mapping — keep in sync with your annotation tool
CLASS_NAMES = {0: "uncapped", 1: "capped"}


# ──────────────────────────────────────────────────────────
#  STEP 1 ▸ DATASET VALIDATION
#  Catches bad files before any training happens.
# ──────────────────────────────────────────────────────────
def validate_dataset(img_dir: Path, lbl_dir: Path) -> list[tuple]:
    """
    Scans images/ and labels/ directories.
    Returns a list of (img_path, lbl_path, class_id) tuples
    that are safe to use for training.

    Skips files that have:
      • No matching label file
      • Empty label file
      • Malformed lines (wrong column count)
      • Class ids not in CLASS_NAMES
    """
    print("\n[1/5] Validating dataset …")

    valid_pairs   = []   # (img_path, lbl_path, class_id)
    skipped       = []
    class_counts  = Counter()

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in image_exts:
            continue

        lbl_path = lbl_dir / f"{img_path.stem}.txt"

        # ── label file must exist ──
        if not lbl_path.exists():
            skipped.append((img_path.name, "no matching label file"))
            continue

        # ── label file must not be empty ──
        lines = lbl_path.read_text().strip().splitlines()
        if not lines:
            skipped.append((img_path.name, "empty label file"))
            continue

        # ── every line must have exactly 5 columns ──
        file_ok   = True
        file_classes = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                skipped.append((img_path.name, f"malformed line: '{line.strip()}'"))
                file_ok = False
                break

            class_id = int(parts[0])
            if class_id not in CLASS_NAMES:
                skipped.append((img_path.name, f"unknown class id: {class_id}"))
                file_ok = False
                break

            # ── bounding-box values must be in [0, 1] ──
            coords = list(map(float, parts[1:]))
            if any(v < 0 or v > 1 for v in coords):
                skipped.append((img_path.name, "bbox coords out of [0,1] range"))
                file_ok = False
                break

            file_classes.append(class_id)

        if file_ok:
            # Use the FIRST class in the label for stratification
            primary_class = file_classes[0]
            valid_pairs.append((img_path, lbl_path, primary_class))
            class_counts.update(file_classes)

    # ── print summary ──
    print(f"  ✓ Valid image-label pairs : {len(valid_pairs)}")
    print(f"  ✗ Skipped                 : {len(skipped)}")
    for name, reason in skipped:
        print(f"      • {name}  →  {reason}")

    print("\n  Class distribution in valid dataset:")
    for cid, count in sorted(class_counts.items()):
        label = CLASS_NAMES.get(cid, f"class_{cid}")
        print(f"      [{cid}] {label:<12} : {count} annotations")

    if len(valid_pairs) < 20:
        print(
            "\n  ⚠  WARNING: Very small dataset (<20 samples). "
            "Model accuracy will be limited. Consider collecting more images."
        )

    # Warn about class imbalance (>3:1 ratio)
    counts = list(class_counts.values())
    if counts and max(counts) / max(min(counts), 1) > 3:
        print(
            "\n  ⚠  WARNING: Class imbalance detected. "
            "Consider augmenting the minority class or adjusting cls weight."
        )

    return valid_pairs


# ──────────────────────────────────────────────────────────
#  STEP 2 ▸ DATASET SPLIT  (stratified)
#  Stratified split keeps class ratios equal in train + val.
# ──────────────────────────────────────────────────────────
def setup_yolo_dataset(valid_pairs: list[tuple]) -> tuple[int, int]:
    """
    Copies validated files into yolo_dataset/train and yolo_dataset/val
    using a stratified 80/20 split.

    Stratified split = each split has the same class ratio as the whole
    dataset, which prevents one class from being over-represented in val.
    """
    print("\n[2/5] Creating train/val split …")

    # Clean previous run
    if os.path.exists(YOLO_DIR):
        shutil.rmtree(YOLO_DIR)

    for split in ["train", "val"]:
        os.makedirs(f"{YOLO_DIR}/{split}/images", exist_ok=True)
        os.makedirs(f"{YOLO_DIR}/{split}/labels",  exist_ok=True)

    # Unzip into parallel lists for sklearn
    img_paths, lbl_paths, class_ids = zip(*valid_pairs)

    # stratify=class_ids ensures balanced class ratio in each split
    train_imgs, val_imgs, train_lbls, val_lbls = train_test_split(
        img_paths, lbl_paths,
        test_size=0.2,
        random_state=42,
        stratify=class_ids,   # ← KEY: prevents imbalanced splits
    )

    def copy_files(imgs, lbls, split_name):
        for img, lbl in zip(imgs, lbls):
            shutil.copy(img, f"{YOLO_DIR}/{split_name}/images/{img.name}")
            shutil.copy(lbl, f"{YOLO_DIR}/{split_name}/labels/{lbl.name}")

    copy_files(train_imgs, train_lbls, "train")
    copy_files(val_imgs,   val_lbls,   "val")

    print(f"  Train : {len(train_imgs)} images")
    print(f"  Val   : {len(val_imgs)}   images")
    return len(train_imgs), len(val_imgs)


# ──────────────────────────────────────────────────────────
#  STEP 3 ▸ YAML CONFIG
# ──────────────────────────────────────────────────────────
def create_yaml():
    """
    Creates the YOLO data config file.
    Uses absolute path so the file works from any working directory.
    """
    print("\n[3/5] Writing pen_data.yaml …")

    config = {
        "path"  : str(Path(YOLO_DIR).resolve()),
        "train" : "train/images",
        "val"   : "val/images",
        "nc"    : len(CLASS_NAMES),
        "names" : {k: v for k, v in CLASS_NAMES.items()},
    }

    with open(YAML_FILE, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"  Saved → {YAML_FILE}")
    print(f"  Classes: {CLASS_NAMES}")


# ──────────────────────────────────────────────────────────
#  STEP 4 ▸ DEVICE DETECTION
#  Automatically picks GPU if available, CPU otherwise.
#  Never crashes due to wrong device string.
# ──────────────────────────────────────────────────────────
def resolve_device(requested: str) -> str:
    """
    Returns the best available device string.
    Priority: user request → CUDA GPU → Apple MPS → CPU
    """
    if requested == "auto":
        if torch.cuda.is_available():
            device = "0"   # first CUDA GPU
            name   = torch.cuda.get_device_name(0)
            print(f"\n  GPU detected → {name}  (CUDA device 0)")
        elif torch.backends.mps.is_available():
            device = "mps"
            print("\n  Apple MPS detected → using MPS")
        else:
            device = "cpu"
            print("\n  No GPU found → falling back to CPU")
    elif requested == "gpu":
        if torch.cuda.is_available():
            device = "0"
        else:
            print("  ⚠  GPU requested but CUDA not available → using CPU")
            device = "cpu"
    else:
        device = "cpu"

    return device


# ──────────────────────────────────────────────────────────
#  STEP 5 ▸ TRAINING
# ──────────────────────────────────────────────────────────
def train_model(device: str, epochs: int, n_train: int):
    """
    Loads YOLOv8 weights and starts training with a carefully
    tuned set of hyperparameters for a small industrial dataset.
    """
    print(f"\n[4/5] Training  (device={device}, epochs={epochs}) …")

    model = YOLO(MODEL_BASE)

    # ── Batch size heuristic ──────────────────────────────
    # Small dataset  → smaller batch to see more variety per update
    # GPU            → can afford batch=16; CPU keep it at 8 to save RAM
    batch = 8 if device == "cpu" else 16

    # ── Epoch / patience heuristic ───────────────────────
    # patience=20 means: stop if val/loss doesn't improve for 20 epochs.
    # This is safe early-stopping — avoids wasting time AND overfitting.
    patience = 20

    results = model.train(
        # ── data ──────────────────────────────────────────
        data        = YAML_FILE,
        imgsz       = 640,        # standard YOLOv8 resolution

        # ── run config ────────────────────────────────────
        epochs      = epochs,
        batch       = batch,
        device      = device,
        workers     = 4 if device != "cpu" else 2,

        # ── output ────────────────────────────────────────
        project     = PROJECT_DIR,
        name        = RUN_NAME,
        exist_ok    = True,       # overwrite previous run

        # ── stopping ──────────────────────────────────────
        patience    = patience,   # early stopping

        # ── optimizer & learning rate ─────────────────────
        optimizer   = "AdamW",    # AdamW > SGD on small datasets
        lr0         = 0.001,      # lower initial LR for fine-tuning on small data
        lrf         = 0.01,       # final LR = lr0 * lrf (cosine decay)
        momentum    = 0.937,
        weight_decay= 0.0005,

        # ── loss weights ──────────────────────────────────
        # cls=2.0 tells YOLO to penalise classification errors more heavily.
        # This directly helps with uncapped vs capped confusion.
        cls         = 2.0,
        box         = 7.5,        # standard box regression weight
        dfl         = 1.5,

        # ── regularisation ────────────────────────────────
        label_smoothing = 0.05,   # small smoothing; 0.1 was slightly too high
        dropout         = 0.0,    # YOLOv8n/s don't need additional dropout

        # ── augmentation (safe for industrial images) ─────
        augment     = True,
        hsv_h       = 0.015,      # tiny hue jitter
        hsv_s       = 0.5,        # saturation
        hsv_v       = 0.4,        # brightness
        degrees     = 5,          # small rotation — pens lie on conveyor
        translate   = 0.1,
        scale       = 0.3,        # scale jitter
        shear       = 2.0,
        flipud      = 0.0,        # pens are NOT vertically symmetric → OFF
        fliplr      = 0.5,        # horizontal flip is safe
        mosaic      = 0.5,        # mosaic augmentation at 50 % probability
        mixup       = 0.0,        # mixup can confuse binary classes → OFF
        copy_paste  = 0.0,

        # ── reproducibility ───────────────────────────────
        seed        = 42,

        # ── output artefacts ──────────────────────────────
        # YOLO automatically saves:
        #   confusion_matrix.png, results.png, val_batch*.jpg
        save        = True,
        save_period = -1,         # only save best + last (saves disk space)
        plots       = True,       # generate result plots after training
    )

    return model, results


# ──────────────────────────────────────────────────────────
#  STEP 6 ▸ POST-TRAINING VALIDATION
# ──────────────────────────────────────────────────────────
def run_validation(model: YOLO):
    """
    Runs a final validation pass on the val split using the
    best saved weights and prints key metrics.
    """
    print("\n[5/5] Running final validation …")

    best_weights = Path(PROJECT_DIR) / RUN_NAME / "weights" / "best.pt"
    if not best_weights.exists():
        print(f"  ⚠  best.pt not found at {best_weights} — skipping validation")
        return

    best_model = YOLO(str(best_weights))
    metrics = best_model.val(
        data    = YAML_FILE,
        imgsz   = 640,
        split   = "val",
        plots   = True,
        verbose = True,
    )

    print("\n  ── Validation Metrics ──────────────────────────")
    print(f"  mAP@50      : {metrics.box.map50:.4f}")
    print(f"  mAP@50-95   : {metrics.box.map:.4f}")
    print(f"  Precision   : {metrics.box.mp:.4f}")
    print(f"  Recall      : {metrics.box.mr:.4f}")
    print("  ────────────────────────────────────────────────")
    print(f"\n  Best model saved → {best_weights}")
    print(f"  All results    → {Path(PROJECT_DIR) / RUN_NAME}")


# ──────────────────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Pen Cap Detection — YOLOv8 Training Pipeline"
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cpu", "gpu"],
        help="Device: 'auto' (recommended) | 'cpu' | 'gpu'"
    )
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Maximum training epochs (default: 100)"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  PEN CAP DETECTION — YOLOv8 TRAINING PIPELINE")
    print("=" * 60)

    # ── Validate paths ─────────────────────────────────────
    img_dir = Path(SOURCE_DIR) / "images"
    lbl_dir = Path(SOURCE_DIR) / "labels"

    for d in [img_dir, lbl_dir]:
        if not d.exists():
            print(f"\n  ✗  Directory not found: {d}")
            print("     Make sure 'final_dataset/images/' and 'final_dataset/labels/' exist.")
            sys.exit(1)

    # ── Run pipeline ───────────────────────────────────────
    valid_pairs         = validate_dataset(img_dir, lbl_dir)
    if not valid_pairs:
        print("\n  ✗  No valid data found. Aborting.")
        sys.exit(1)

    n_train, _n_val     = setup_yolo_dataset(valid_pairs)
    create_yaml()

    device              = resolve_device(args.device)
    model, _results     = train_model(device, args.epochs, n_train)

    run_validation(model)

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print(f"  Results folder : {Path(PROJECT_DIR) / RUN_NAME}")
    print(f"  Best weights   : {Path(PROJECT_DIR) / RUN_NAME / 'weights' / 'best.pt'}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()