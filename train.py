# train.py
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from build_dataset import build_dataloaders
from model import PoseToGloss


# -------------------------
# Config
# -------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 50
PATIENCE = 8
LR = 3e-4
WEIGHT_DECAY = 3e-4

# -------------------------
# Training Function
# -------------------------
def train():
    train_loader, val_loader, num_classes = build_dataloaders()

    model = PoseToGloss(input_dim=384, num_classes=num_classes).to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    best_val_acc = 0
    patience_counter = 0

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")

        # -------------------------
        # Train Phase
        # -------------------------
        model.train()
        train_loss = 0
        train_preds = []
        train_labels = []

        for x, y in tqdm(train_loader):
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()

            # Gradient clipping (important!)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            train_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(y.cpu().numpy())

        train_acc = accuracy_score(train_labels, train_preds)

        # -------------------------
        # Validation Phase
        # -------------------------
        model.eval()
        val_loss = 0
        val_preds = []
        val_labels = []

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)

                logits = model(x)
                loss = criterion(logits, y)

                val_loss += loss.item()

                preds = torch.argmax(logits, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(y.cpu().numpy())

        val_acc = accuracy_score(val_labels, val_preds)

        scheduler.step()

        print(f"Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val   Loss: {val_loss/len(val_loader):.4f} | Val   Acc: {val_acc:.4f}")

        # -------------------------
        # Early Stopping
        # -------------------------
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                "model": model.state_dict(),
                "gloss2id": train_loader.dataset.gloss_to_id
            }, "models/pose2gloss.pt")
            print("✓ Best model saved")
        else:
            patience_counter += 1
            print(f"Patience: {patience_counter}/{PATIENCE}")

        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    print("\nTraining complete.")
    print(f"Best Validation Accuracy: {best_val_acc:.4f}")

    # -------------------------
    # Confusion Matrix
    # -------------------------
    plot_confusion_matrix(val_labels, val_preds)


# -------------------------
# Confusion Matrix Plot
# -------------------------
def plot_confusion_matrix(labels, preds):
    cm = confusion_matrix(labels, preds)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=False, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()


if __name__ == "__main__":
    train()