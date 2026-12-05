"""UrbanSound8K dataset loading with the predefined fold split."""

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from config import AUDIO_DIR, CLASS_NAMES, METADATA_PATH
from src.preprocessing import preprocess_file


class UrbanSoundDataset(Dataset):
    def __init__(self, folds, metadata_path=METADATA_PATH, audio_dir=AUDIO_DIR):
        self.metadata_path = Path(metadata_path)
        self.audio_dir = Path(audio_dir)

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata CSV not found: {self.metadata_path}. "
                "Download UrbanSound8K and place it in data/UrbanSound8K."
            )

        metadata = pd.read_csv(self.metadata_path)
        self.rows = metadata[metadata["fold"].isin(folds)].reset_index(drop=True)

        if self.rows.empty:
            raise ValueError(f"No UrbanSound8K rows found for folds: {folds}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        audio_path = self.audio_dir / f"fold{int(row['fold'])}" / row["slice_file_name"]

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        features = preprocess_file(str(audio_path))
        label = int(row["classID"])
        return features, torch.tensor(label, dtype=torch.long)


def create_datasets():
    """Use folds 1–8 for training, 9 for validation, and 10 for testing."""
    train_set = UrbanSoundDataset(range(1, 9))
    validation_set = UrbanSoundDataset([9])
    test_set = UrbanSoundDataset([10])
    return train_set, validation_set, test_set
