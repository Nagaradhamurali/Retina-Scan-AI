"""
Intraocular Tumor Classification — Training Script
=====================================================
Fine-tunes a ResNet50 model pretrained on ImageNet to classify
UWF fundus images into 6 categories of intraocular tumors.

Classes:
  0 - Choroidal Hemangioma (CH)
  1 - Choroidal Osteoma (CO)
  2 - Normal
  3 - Retinal Capillary Hemangioma (RCH)
  4 - Retinoblastoma (RB)
  5 - Uveal Melanoma (UM)

Usage:
  python train_model.py
"""

import os
import json
import copy
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

# Note: scikit-learn imports omitted to prevent Windows/Python 3.13 OpenMP deadlocks


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "UWF Fundus Images of Intraocular Tumors",
)
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
MODEL_PATH = os.path.join(OUTPUT_DIR, "best_model.pth")
CLASS_NAMES_PATH = os.path.join(OUTPUT_DIR, "class_names.json")

IMG_SIZE = 224          # ResNet50 input size
BATCH_SIZE = 16
NUM_EPOCHS = 25
EARLY_STOP_PATIENCE = 5
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0         # Set to 0 for Windows compatibility

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_transforms():
    """Return train and val/test transforms."""
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(
            brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05
        ),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_transform, val_transform


def stratified_split(indices, targets, test_ratio, random_state=42):
    """Split indices in a stratified manner per class without external dependencies."""
    rng = np.random.RandomState(random_state)
    train_indices = []
    test_indices = []
    for cls in np.unique(targets):
        cls_idx = indices[targets == cls].copy()
        rng.shuffle(cls_idx)
        split_point = int(len(cls_idx) * (1 - test_ratio))
        train_indices.extend(cls_idx[:split_point])
        test_indices.extend(cls_idx[split_point:])
    return np.array(train_indices), np.array(test_indices)


def build_datasets():
    """Load the dataset and split into train/val/test with stratification."""
    # Load full dataset with val_transform first just to read labels
    _, val_transform = get_transforms()
    full_dataset = datasets.ImageFolder(DATA_DIR, transform=val_transform)

    class_names = full_dataset.classes
    targets = np.array(full_dataset.targets)
    indices = np.arange(len(full_dataset))

    # Stratified split: 80% train, 10% val, 10% test
    train_idx, temp_idx = stratified_split(
        indices, targets, test_ratio=0.2, random_state=42
    )
    temp_targets = targets[temp_idx]
    val_idx, test_idx = stratified_split(
        temp_idx, temp_targets, test_ratio=0.5, random_state=42
    )

    # Build separate datasets with appropriate transforms
    train_transform, _ = get_transforms()

    train_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(DATA_DIR, transform=val_transform)
    test_dataset = datasets.ImageFolder(DATA_DIR, transform=val_transform)

    train_subset = Subset(train_dataset, train_idx)
    val_subset = Subset(val_dataset, val_idx)
    test_subset = Subset(test_dataset, test_idx)

    print(f"\n{'='*50}")
    print(f"Dataset Split Summary")
    print(f"{'='*50}")
    print(f"  Classes: {class_names}")
    print(f"  Total images: {len(full_dataset)}")
    print(f"  Train: {len(train_subset)}")
    print(f"  Val:   {len(val_subset)}")
    print(f"  Test:  {len(test_subset)}")

    # Print per-class distribution
    for split_name, split_idx in [("Train", train_idx), ("Val", val_idx), ("Test", test_idx)]:
        split_targets = targets[split_idx]
        counts = {class_names[i]: int(np.sum(split_targets == i)) for i in range(len(class_names))}
        print(f"  {split_name} distribution: {counts}")

    return train_subset, val_subset, test_subset, class_names, targets[train_idx]


def compute_class_weights(train_targets, num_classes):
    """Compute inverse-frequency class weights for imbalanced data."""
    class_counts = np.bincount(train_targets, minlength=num_classes).astype(float)
    # Inverse frequency weighting
    total = class_counts.sum()
    weights = total / (num_classes * class_counts)
    # Clamp maximum weight to prevent instability
    weights = np.clip(weights, 1.0, 15.0)
    print(f"\n  Class weights: {dict(enumerate(np.round(weights, 2)))}")
    return torch.FloatTensor(weights).to(DEVICE)


def build_model(num_classes):
    """Build a ResNet50 model with a custom classifier head."""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

    # Freeze early layers (conv1 through layer2)
    for name, param in model.named_parameters():
        if "layer3" not in name and "layer4" not in name and "fc" not in name:
            param.requires_grad = False

    # Replace the classifier head
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes),
    )

    model = model.to(DEVICE)

    # Count trainable parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\n  Model: ResNet50 (pretrained)")
    print(f"  Total params: {total:,}")
    print(f"  Trainable params: {trainable:,}")
    print(f"  Device: {DEVICE}")
    if DEVICE.type == "cpu":
        print("  Notice: Running on CPU (~4-5 mins per epoch).")
        print("  Tip: For ~15x faster GPU training on your NVIDIA RTX 4050, run:")
        print("       pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124\n")

    return model


def train_one_epoch(model, dataloader, criterion, optimizer, epoch=1, total_epochs=NUM_EPOCHS):
    """Train for one epoch. Returns average loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    num_batches = len(dataloader)
    start_time = time.time()

    for batch_idx, (inputs, labels) in enumerate(dataloader, 1):
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # Update batch progress every 5 batches (and on the last batch)
        if batch_idx % 5 == 0 or batch_idx == num_batches:
            elapsed = time.time() - start_time
            rate = batch_idx / elapsed if elapsed > 0 else 0
            eta = (num_batches - batch_idx) / rate if rate > 0 else 0
            batch_loss = running_loss / total
            batch_acc = correct / total
            percent = (batch_idx / num_batches) * 100
            print(
                f"\r    [Epoch {epoch:02d}/{total_epochs}] Batch {batch_idx:03d}/{num_batches:03d} ({percent:5.1f}%) "
                f"| Loss: {batch_loss:.4f} Acc: {batch_acc:.4f} | ETA: {int(eta)}s",
                end="",
                flush=True,
            )

    print()  # newline after batches complete
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, dataloader, criterion, desc="Val"):
    """Evaluate the model. Returns average loss and accuracy."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    num_batches = len(dataloader)

    for batch_idx, (inputs, labels) in enumerate(dataloader, 1):
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        if batch_idx % 5 == 0 or batch_idx == num_batches:
            percent = (batch_idx / num_batches) * 100
            print(
                f"\r    ↳ Evaluating [{desc}] Batch {batch_idx:02d}/{num_batches:02d} ({percent:5.1f}%)",
                end="",
                flush=True,
            )

    print()
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def get_predictions(model, dataloader):
    """Get all predictions and true labels from a dataloader."""
    model.eval()
    all_preds = []
    all_labels = []

    for inputs, labels in dataloader:
        inputs = inputs.to(DEVICE)
        outputs = model(inputs)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy() if hasattr(labels, "cpu") else labels.numpy())

    return np.array(all_preds), np.array(all_labels)


def plot_training_curves(history, output_dir):
    """Save training loss and accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=3)
    ax1.plot(epochs, history["val_loss"], "r-o", label="Val Loss", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Acc", markersize=3)
    ax2.plot(epochs, history["val_acc"], "r-o", label="Val Acc", markersize=3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training & Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\n  Training curves saved to: {path}")


def compute_confusion_matrix(y_true, y_pred, num_classes):
    """Compute confusion matrix using NumPy."""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def plot_confusion_matrix(y_true, y_pred, class_names, output_dir):
    """Save a confusion matrix plot using pure Matplotlib."""
    num_classes = len(class_names)
    cm = compute_confusion_matrix(y_true, y_pred, num_classes)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(num_classes),
        yticks=np.arange(num_classes),
        xticklabels=class_names,
        yticklabels=class_names,
        title="Confusion Matrix (Test Set)",
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 1
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved to: {path}")


def format_classification_report(y_true, y_pred, class_names):
    """Generate precision, recall, f1-score report per class."""
    num_classes = len(class_names)
    cm = compute_confusion_matrix(y_true, y_pred, num_classes)
    lines = [f"{'Class':<35} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}"]
    lines.append("-" * 79)

    total_support = len(y_true)
    total_correct = np.trace(cm)
    f1_list, prec_list, rec_list = [], [], []

    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = cm[i, :].sum()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        prec_list.append(prec)
        rec_list.append(rec)
        f1_list.append(f1)
        lines.append(f"{name:<35} {prec:>10.4f} {rec:>10.4f} {f1:>10.4f} {support:>10d}")

    lines.append("-" * 79)
    acc = total_correct / total_support if total_support > 0 else 0.0
    macro_prec = np.mean(prec_list)
    macro_rec = np.mean(rec_list)
    macro_f1 = np.mean(f1_list)
    lines.append(f"{'Accuracy':<35} {'':>10} {'':>10} {acc:>10.4f} {total_support:>10d}")
    lines.append(f"{'Macro Avg':<35} {macro_prec:>10.4f} {macro_rec:>10.4f} {macro_f1:>10.4f} {total_support:>10d}")
    return "\n".join(lines)


def main():
    print("\n" + "=" * 60)
    print("  INTRAOCULAR TUMOR CLASSIFICATION — TRAINING")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── 1. Data ──
    train_subset, val_subset, test_subset, class_names, train_targets = build_datasets()
    num_classes = len(class_names)

    use_pin_memory = (DEVICE.type == "cuda")

    train_loader = DataLoader(
        train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=use_pin_memory
    )
    val_loader = DataLoader(
        val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=use_pin_memory
    )
    test_loader = DataLoader(
        test_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=use_pin_memory
    )

    # ── 2. Class weights ──
    class_weights = compute_class_weights(train_targets, num_classes)

    # ── 3. Model ──
    model = build_model(num_classes)

    # ── 4. Loss, Optimizer, Scheduler ──
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    # ── 5. Training loop ──
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_model_state = None
    patience_counter = 0

    print(f"\n{'='*50}")
    print(f"Starting training for {NUM_EPOCHS} epochs...")
    print(f"{'='*50}\n", flush=True)

    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, epoch=epoch, total_epochs=NUM_EPOCHS
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, desc="Validation")
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        epoch_time = time.time() - epoch_start
        lr = optimizer.param_groups[0]["lr"]

        print(
            f"  Epoch {epoch:02d}/{NUM_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
            f"LR: {lr:.6f} | {epoch_time:.1f}s",
            flush=True,
        )

        # Early stopping check
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
            print(f"    ✓ New best model (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\n  Early stopping at epoch {epoch} (no improvement for {EARLY_STOP_PATIENCE} epochs)")
                break

    total_time = time.time() - start_time
    print(f"\n  Training completed in {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Best validation accuracy: {best_val_acc:.4f}")

    # ── 6. Save best model ──
    model.load_state_dict(best_model_state)
    torch.save(
        {
            "model_state_dict": best_model_state,
            "class_names": class_names,
            "num_classes": num_classes,
            "img_size": IMG_SIZE,
        },
        MODEL_PATH,
    )
    print(f"  Model saved to: {MODEL_PATH}")

    # Save class names separately for the web app
    with open(CLASS_NAMES_PATH, "w") as f:
        json.dump(class_names, f)
    print(f"  Class names saved to: {CLASS_NAMES_PATH}")

    # ── 7. Evaluate on test set ──
    print(f"\n{'='*50}")
    print(f"Test Set Evaluation")
    print(f"{'='*50}")

    test_loss, test_acc = evaluate(model, test_loader, criterion)
    print(f"\n  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")

    y_pred, y_true = get_predictions(model, test_loader)
    print(f"\n  Classification Report:\n")
    print(format_classification_report(y_true, y_pred, class_names))

    # ── 8. Plots ──
    plot_training_curves(history, OUTPUT_DIR)
    plot_confusion_matrix(y_true, y_pred, class_names, OUTPUT_DIR)

    print(f"\n{'='*50}")
    print(f"  All done! Files saved in: {OUTPUT_DIR}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
