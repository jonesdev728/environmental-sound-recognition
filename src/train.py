"""Train the CNN using UrbanSound8K folds 1–8 and validate on fold 9."""

import json
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE, CLASS_NAMES, EPOCHS, LEARNING_RATE, MODEL_DIR,
    MODEL_PATH, RANDOM_SEED,
)
from src.data_loader import create_datasets
from src.model import SoundCNN


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)

            if training:
                optimizer.zero_grad()

            logits = model(features)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set, validation_set, _ = create_datasets()

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(validation_set, batch_size=BATCH_SIZE)

    model = SoundCNN(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_validation_accuracy = 0.0
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(EPOCHS):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, optimizer, device, training=True
        )
        val_loss, val_accuracy = run_epoch(
            model, validation_loader, criterion, optimizer, device, training=False
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"train loss: {train_loss:.4f}, train acc: {train_accuracy:.3f} | "
            f"val loss: {val_loss:.4f}, val acc: {val_accuracy:.3f}"
        )

        if val_accuracy > best_validation_accuracy:
            best_validation_accuracy = val_accuracy
            torch.save(model.state_dict(), MODEL_PATH)
            with open(MODEL_DIR / "class_names.json", "w", encoding="utf-8") as file:
                json.dump(CLASS_NAMES, file, indent=2)

    print(f"Best validation accuracy: {best_validation_accuracy:.3f}")
    print(f"Best model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
