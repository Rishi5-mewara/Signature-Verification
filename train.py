import os
import sys
import time

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader

from sklearn.metrics import (
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    f1_score,
    classification_report
)

from network import SiameseNetwork
from dataset import MCYTDataset, create_train_val_test_split


# ───────────────── CONFIG ─────────────────
DATASET_ROOT = r"C:\Users\lenovo\Desktop\signature_verification_backend-main (1)\signature_verification_backend-main\MCYT 100"

EPOCHS = 50
LEARNING_RATE = 5e-5
BATCH_SIZE = 16
GENUINE_PAIRS = 100
FORGED_PAIRS = 100
TEST_SIZE = 0.2

BEST_MODEL_PATH = "best_model.pth"
LAST_MODEL_PATH = "model_last.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ───────────────── TRAIN ─────────────────
def train():
    train_df, val_df, _ = create_train_val_test_split(
        root=DATASET_ROOT,
        genuine_pairs_per_person=GENUINE_PAIRS,
        forged_pairs_per_person=FORGED_PAIRS,
        test_size=TEST_SIZE,
    )

    train_loader = DataLoader(MCYTDataset(train_df), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(MCYTDataset(val_df), batch_size=BATCH_SIZE)

    model = SiameseNetwork().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()

    best_acc = 0

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        model.train()
        total_loss = 0

        for img1, img2, label in tqdm(train_loader):
            img1, img2, label = img1.to(device), img2.to(device), label.to(device)

            optimizer.zero_grad()
            output = model(img1, img2).view(label.size(0))

            loss = criterion(output, label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Train Loss: {total_loss/len(train_loader):.4f}")

        acc = validate(model, val_loader)

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)

    torch.save(model.state_dict(), LAST_MODEL_PATH)
    print(f"\nBest Accuracy: {best_acc:.4f}")


# ───────────────── VALIDATE + METRICS ─────────────────
def validate(model, val_loader):
    model.eval()

    y_true = []
    y_scores = []

    with torch.no_grad():
        for img1, img2, label in tqdm(val_loader, desc="Validation"):
            img1, img2 = img1.to(device), img2.to(device)

            output = model(img1, img2).view(label.size(0))
            scores = torch.sigmoid(output).cpu().numpy()

            y_true.extend(label.numpy())
            y_scores.extend(scores)

    # predictions
    y_pred = [1 if s >= 0.5 else 0 for s in y_scores]

    # accuracy
    acc = sum([p == t for p, t in zip(y_pred, y_true)]) / len(y_true)
    print(f"Accuracy: {acc:.4f}")

    # ───── ROC ─────
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.title("ROC Curve")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.savefig("roc_curve.png")
    plt.close()

    # ───── CONFUSION MATRIX ─────
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm).plot()
    plt.title("Confusion Matrix")
    plt.savefig("confusion_matrix.png")
    plt.close()

    # ───── PRECISION-RECALL ─────
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    plt.figure()
    plt.plot(recall, precision)
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.savefig("precision_recall_curve.png")
    plt.close()

    # ───── F1 SCORE ─────
    f1 = f1_score(y_true, y_pred)
    print(f"F1 Score: {f1:.4f}")

    # ───── CLASSIFICATION REPORT ─────
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

    print("\nAll evaluation graphs saved!")

    return acc


# ───────────────── EVALUATE ─────────────────
def evaluate():
    _, _, test_df = create_train_val_test_split(
        root=DATASET_ROOT,
        genuine_pairs_per_person=GENUINE_PAIRS,
        forged_pairs_per_person=FORGED_PAIRS,
        test_size=TEST_SIZE,
    )

    loader = DataLoader(MCYTDataset(test_df), batch_size=BATCH_SIZE)

    model = SiameseNetwork().to(device)
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))

    validate(model, loader)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python train.py train")
        print("  python train.py val")
        print("  python train.py test img1.jpg img2.jpg")
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "train":
        train()
    elif cmd == "val":
        evaluate()
    elif cmd == "test" and len(sys.argv) == 4:
        predict(sys.argv[2], sys.argv[3])
    else:
        print("Usage:")
        print("  python train.py train")
        print("  python train.py val")
        print("  python train.py test img1.jpg img2.jpg")