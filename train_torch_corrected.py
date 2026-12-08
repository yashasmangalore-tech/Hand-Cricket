# train_torch.py
# GPU-enabled training for the hand-gesture classifier.
#
# Expected folders:
#   dataset/0 ... dataset/6 : Kaggle training images
#   mydata/0 ... mydata/6   : your own training images (optional)
#   mytest/0 ... mytest/6   : separately captured own-image validation set (optional)
#   testset/0 ... testset/6 : Kaggle test images; used ONLY for final evaluation
#
# Important:
# - If mytest/ exists and contains images, it is used for model selection.
# - Otherwise, a stratified validation split is created from dataset/.
# - testset/ is never used to select the best epoch.
# - The best model weights are saved to finger_model.pt.

import copy
import math
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_def import NUM_CLASSES, build_model


# ----------------------------- Configuration
SEED = 42
MAX_KAGGLE_PER_CLASS = 1500  # None means use all Kaggle training images per class
OWN_REPEAT = 3              # Oversample own training images; does not create new images
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
VALIDATION_FRACTION = 0.20
EARLY_STOPPING_PATIENCE = 5
MIN_IMPROVEMENT = 1e-4
MODEL_PATH = "finger_model.pt"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    print("Training on GPU:", torch.cuda.get_device_name(0))
else:
    print("CUDA GPU not found - training on CPU.")


# ----------------------------- Data loading
def load_folder(data_dir, max_per_class=None):
    """Load grayscale images from data_dir/0 ... data_dir/(NUM_CLASSES-1)."""
    images, labels = [], []
    data_path = Path(data_dir)

    for label in range(NUM_CLASSES):
        folder_path = data_path / str(label)
        if not folder_path.is_dir():
            continue

        fnames = sorted(
            p for p in folder_path.iterdir()
            if p.is_file() and p.suffix.lower() in
            {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
        )
        fnames = [str(p) for p in fnames]

        if max_per_class is not None and len(fnames) > max_per_class:
            rng = random.Random(SEED + label)
            rng.shuffle(fnames)
            fnames = fnames[:max_per_class]

        for fname in fnames:
            img = cv2.imread(fname, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"Warning: could not read image: {fname}")
                continue
            img = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
            images.append(img.astype(np.float32) / 255.0)
            labels.append(label)

    if not images:
        return (
            np.empty((0, 1, 64, 64), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    X = np.asarray(images, dtype=np.float32).reshape(-1, 1, 64, 64)
    y = np.asarray(labels, dtype=np.int64)
    return X, y


def per_class_counts(y):
    if len(y) == 0:
        return np.zeros(NUM_CLASSES, dtype=np.int64)
    return np.bincount(y, minlength=NUM_CLASSES)


def stratified_split(X, y, validation_fraction=VALIDATION_FRACTION):
    """Deterministic per-class split; each class needs at least 2 images."""
    if len(X) < 2:
        raise ValueError("Not enough Kaggle training images to make a train/validation split.")

    rng = np.random.RandomState(SEED)
    train_indices, val_indices = [], []

    for label in range(NUM_CLASSES):
        class_indices = np.where(y == label)[0]
        if len(class_indices) < 2:
            raise ValueError(
                f"Class {label} has only {len(class_indices)} Kaggle training image(s). "
                "At least 2 per class are needed for a train/validation split."
            )

        rng.shuffle(class_indices)
        n_val = max(1, int(round(len(class_indices) * validation_fraction)))
        n_val = min(n_val, len(class_indices) - 1)  # keep at least one training image
        val_indices.extend(class_indices[:n_val].tolist())
        train_indices.extend(class_indices[n_val:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    train_indices = np.asarray(train_indices, dtype=np.int64)
    val_indices = np.asarray(val_indices, dtype=np.int64)

    return X[train_indices], y[train_indices], X[val_indices], y[val_indices]

# ----------------------------- Load Kaggle training data
X_kaggle, y_kaggle = load_folder("dataset", MAX_KAGGLE_PER_CLASS)
if len(X_kaggle) == 0:
    raise SystemExit(
        "ERROR: No images found in dataset/. Expected folders dataset/0 through "
        f"dataset/{NUM_CLASSES - 1}."
    )

print("Kaggle images loaded per class:", per_class_counts(y_kaggle))

# Prefer a separate, independently captured mytest/ set for model selection.
X_own_val, y_own_val = load_folder("mytest")
use_own_validation = len(X_own_val) > 0

if use_own_validation:
    X_train_kaggle, y_train_kaggle = X_kaggle, y_kaggle
    X_val, y_val = X_own_val, y_own_val
    primary_name = "own validation (mytest)"
    print("Own validation images per class:", per_class_counts(y_val))
else:
    print("No usable mytest/ images found.")
    print(
    f"Creating a stratified "
    f"{int((1 - VALIDATION_FRACTION) * 100)}% training split "
    f"and {int(VALIDATION_FRACTION * 100)}% validation split "
    f"from dataset/."
    )
    X_train_kaggle, y_train_kaggle, X_val, y_val = stratified_split(
        X_kaggle, y_kaggle
    )
    primary_name = "Kaggle validation split"
    print("Kaggle training split per class:", per_class_counts(y_train_kaggle))
    print("Kaggle validation split per class:", per_class_counts(y_val))

# Add only mydata/ to training data, never to validation.
parts_X = [X_train_kaggle]
parts_y = [y_train_kaggle]
X_own, y_own = load_folder("mydata_mirrored")

if len(X_own) > 0:
    print(
        "Own training images per class:",
        per_class_counts(y_own),
        f"(each used {OWN_REPEAT}x)"
    )
    for _ in range(OWN_REPEAT):
        parts_X.append(X_own)
        parts_y.append(y_own)
else:
    print("No usable mydata/ images found - training without own webcam images.")

X_train = np.concatenate(parts_X, axis=0)
y_train = np.concatenate(parts_y, axis=0)

if len(X_train) < 2:
    raise SystemExit("ERROR: Not enough training images.")

# Load Kaggle test set for final evaluation only. It does NOT choose the best epoch.
X_test, y_test = load_folder("testset")
if len(X_test) > 0:
    print("Kaggle test images per class (final evaluation only):", per_class_counts(y_test))
else:
    print("No usable testset/ images found; skipping final Kaggle test evaluation.")

print("Total training images (including repeats):", len(X_train))
print("Model selection metric:", primary_name, "accuracy")


# ----------------------------- Convert arrays to tensors
X_train_t = torch.from_numpy(X_train).to(device)
y_train_t = torch.from_numpy(y_train).to(device)
X_val_t = torch.from_numpy(X_val).to(device)
y_val_t = torch.from_numpy(y_val).to(device)

if len(X_test) > 0:
    X_test_t = torch.from_numpy(X_test).to(device)
    y_test_t = torch.from_numpy(y_test).to(device)


# ----------------------------- GPU augmentation
def augment(x):
    """Mild random rotation, translation, and zoom for grayscale hand images."""
    n = x.size(0)

    def rand():
        return torch.rand(n, device=x.device) * 2.0 - 1.0

    angle = rand() * math.pi
    scale = 1.0 + rand() * 0.08
    tx = rand() * 0.12  # normalized grid coordinates
    ty = rand() * 0.12

    cos = torch.cos(angle) / scale
    sin = torch.sin(angle) / scale

    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, list(x.size()), align_corners=False)
    x = F.grid_sample(
        x, grid, mode="bilinear", padding_mode="border", align_corners=False
    )

    # Small brightness/contrast variation, then clamp to valid normalized range.
    brightness = (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.10
    contrast = 0.90 + torch.rand(n, 1, 1, 1, device=x.device) * 0.20
    x = (x - 0.5) * contrast + 0.5 + brightness
    return x.clamp(0.0, 1.0)


# ----------------------------- Model and metrics
model = build_model(NUM_CLASSES).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2
)


@torch.no_grad()
def evaluate(X, y):
    """Return mean loss, accuracy, and predictions for a dataset."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    preds = []

    for start in range(0, len(X), 256):
        xb = X[start:start + 256]
        yb = y[start:start + 256]
        logits = model(xb)
        loss = loss_fn(logits, yb)
        total_loss += loss.item() * len(xb)
        batch_preds = logits.argmax(dim=1)
        total_correct += (batch_preds == yb).sum().item()
        preds.append(batch_preds)

    if len(X) == 0:
        return float("nan"), float("nan"), torch.empty(0, dtype=torch.long, device=device)

    return (
        total_loss / len(X),
        total_correct / len(X),
        torch.cat(preds),
    )


def print_per_class(X, y):
    _, acc, preds = evaluate(X, y)
    print(f"Overall accuracy: {acc * 100:.2f}%")
    for c in range(NUM_CLASSES):
        mask = y == c
        count = int(mask.sum().item())
        if count:
            class_acc = (preds[mask] == c).float().mean().item()
            print(f"  class {c}: {class_acc * 100:5.1f}% ({count} images)")


# ----------------------------- Training with early stopping
best_acc = -1.0
best_state = None
best_epoch = 0
epochs_without_improvement = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    order = torch.randperm(len(X_train_t), device=device)
    total_loss = 0.0
    total_correct = 0
    total_seen = 0

    for start in range(0, len(order), BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        # Skip singleton batches only if the model has BatchNorm layers.
        # This conservative rule avoids BatchNorm errors for common CNNs.
        if len(idx) < 2:
            continue

        xb = augment(X_train_t[idx])
        yb = y_train_t[idx]

        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(idx)
        total_correct += (logits.argmax(dim=1) == yb).sum().item()
        total_seen += len(idx)

    train_loss = total_loss / max(total_seen, 1)
    train_acc = total_correct / max(total_seen, 1)

    val_loss, val_acc, _ = evaluate(X_val_t, y_val_t)
    scheduler.step(val_acc)
    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch {epoch:2d}/{EPOCHS}  "
        f"loss {train_loss:.4f}  train {train_acc * 100:.1f}%  |  "
        f"{primary_name} loss {val_loss:.4f}  accuracy {val_acc * 100:.1f}%  "
        f"lr {current_lr:.2e}"
    )

    if val_acc > best_acc + MIN_IMPROVEMENT:
        best_acc = val_acc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
        torch.save(best_state, MODEL_PATH)
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
        print(
            f"Early stopping: validation accuracy did not improve for "
            f"{EARLY_STOPPING_PATIENCE} consecutive epochs."
        )
        break


# ----------------------------- Final evaluation
if best_state is None:
    raise SystemExit("ERROR: Training did not produce a valid model checkpoint.")

model.load_state_dict(best_state)
torch.save(model.state_dict(), MODEL_PATH)

print(f"\nBest epoch: {best_epoch} ({primary_name} accuracy {best_acc * 100:.2f}%)")
print(f"Best model weights saved to: {MODEL_PATH}")

print(f"\nPer-class accuracy on {primary_name}:")
print_per_class(X_val_t, y_val_t)

if len(X_test) > 0:
    print("\nFinal evaluation on Kaggle test set (not used for model selection):")
    print_per_class(X_test_t, y_test_t)

print("\nTraining complete.")
