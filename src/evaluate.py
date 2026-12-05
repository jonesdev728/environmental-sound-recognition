"""Evaluate the saved model on the held-out UrbanSound8K test fold."""

import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from config import BATCH_SIZE, CLASS_NAMES, MODEL_PATH
from src.data_loader import UrbanSoundDataset
from src.model import SoundCNN


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run: python -m src.train")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_set = UrbanSoundDataset([10])
    loader = DataLoader(test_set, batch_size=BATCH_SIZE)

    model = SoundCNN(num_classes=len(CLASS_NAMES)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    actual, predicted = [], []
    with torch.no_grad():
        for features, labels in loader:
            outputs = model(features.to(device))
            predicted.extend(outputs.argmax(dim=1).cpu().tolist())
            actual.extend(labels.tolist())

    print(classification_report(actual, predicted, target_names=CLASS_NAMES, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(actual, predicted))


if __name__ == "__main__":
    main()
