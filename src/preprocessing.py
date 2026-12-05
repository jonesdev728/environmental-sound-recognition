"""Shared audio preprocessing for training and inference."""

import librosa
import numpy as np
import torch

from config import (
    DURATION_SECONDS,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    SAMPLES_PER_CLIP,
)


def load_audio(file_path: str):
    """Load audio as mono at the project's target sample rate."""
    waveform, _ = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True,
        duration=DURATION_SECONDS,
    )
    return waveform


def waveform_to_log_mel(waveform: np.ndarray) -> torch.Tensor:
    """Convert a waveform to a normalized [1, n_mels, time] tensor."""
    if waveform.size == 0:
        raise ValueError("The audio recording is empty or could not be decoded.")

    # Standardize every clip to exactly four seconds.
    if len(waveform) < SAMPLES_PER_CLIP:
        waveform = np.pad(waveform, (0, SAMPLES_PER_CLIP - len(waveform)))
    else:
        waveform = waveform[:SAMPLES_PER_CLIP]

    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # Per-recording standardization helps keep feature scales consistent.
    mean = float(log_mel.mean())
    std = float(log_mel.std())
    log_mel = (log_mel - mean) / (std + 1e-6)

    return torch.tensor(log_mel, dtype=torch.float32).unsqueeze(0)


def preprocess_file(file_path: str) -> torch.Tensor:
    """Complete preprocessing path used by both training and the app."""
    waveform = load_audio(file_path)
    return waveform_to_log_mel(waveform)
