from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "UrbanSound8K"
AUDIO_DIR = DATA_DIR / "audio"
METADATA_PATH = DATA_DIR / "metadata" / "UrbanSound8K.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "environmental_sound_cnn.pth"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

# Audio configuration (must remain consistent during training and prediction)
SAMPLE_RATE = 22_050
DURATION_SECONDS = 4
SAMPLES_PER_CLIP = SAMPLE_RATE * DURATION_SECONDS
N_MELS = 128
N_FFT = 2_048
HOP_LENGTH = 512

# Training configuration
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
RANDOM_SEED = 42
NUM_CLASSES = 10

CLASS_NAMES = [
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "jackhammer",
    "siren",
    "street_music",
]
