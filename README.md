# AI-Based Environmental Sound Recognition

## Project Overview

This project is an AI-powered application designed to identify environmental sounds using deep learning. It uses a Convolutional Neural Network (CNN) trained on the UrbanSound8K dataset to classify audio recordings into 10 different sound categories.

Users can upload an audio recording through a Streamlit web interface and receive a predicted sound category along with a confidence score.

The purpose of this project is to demonstrate how machine learning and audio signal processing can be combined to recognize everyday environmental sounds.

## Features

- Upload WAV, MP3, or FLAC audio recordings.
- Play uploaded recordings directly in the application.
- Automatically preprocess audio into Log-Mel Spectrograms.
- Classify recordings using a trained PyTorch CNN.
- Display the predicted sound category and confidence percentage.
- Visualize prediction scores across all 10 categories.
- Display information about the model's evaluation performance.

## Supported Sound Categories

1. Air Conditioner
2. Car Horn
3. Children Playing
4. Dog Barking
5. Drilling
6. Engine Idling
7. Gunshot
8. Jackhammer
9. Siren
10. Street Music

## Technologies Used

- **Python:** Primary programming language
- **PyTorch:** CNN implementation, training, and inference
- **Librosa:** Audio loading and feature extraction
- **NumPy:** Numerical operations
- **Pandas:** Dataset metadata processing
- **Scikit-learn:** Model evaluation
- **Streamlit:** Interactive web application

## Dataset

The project uses the UrbanSound8K dataset, which contains 8,732 labeled environmental audio recordings across 10 categories.

The dataset is divided using its official folds:

- Training: Folds 1–8 (7,079 recordings)
- Validation: Fold 9 (816 recordings)
- Testing: Fold 10 (837 recordings)

Audio preprocessing includes converting recordings to mono, resampling to 22,050 Hz, padding or trimming to four seconds, extracting 128-band Log-Mel Spectrograms, and normalizing features.

Dataset source: https://urbansounddataset.weebly.com/urbansound8k.html

## Model Architecture

The application uses a custom Convolutional Neural Network developed with PyTorch.

The architecture includes three convolutional blocks with batch normalization, ReLU activation, and max pooling, followed by adaptive average pooling and fully connected layers.

The model produces prediction scores for the 10 environmental sound categories.

## Model Performance

The CNN was trained for 15 epochs using the UrbanSound8K dataset.

| Evaluation Metric | Result |
|---|---|
| Best Validation Accuracy | 74.5% |
| Test Accuracy | Approximately 80.4% |
| Test Recordings | 837 |
| Weighted F1-Score | 0.80 |
| Sound Categories | 10 |

The model performed particularly well on gunshots, car horns, street music, and engine idling.

Siren detection remains a challenge, with some sirens incorrectly classified as air conditioners.

## Installation and Setup

### 1. Requirements

You will need:

- Python and pip
- Git (for cloning the repository)
- A working Python environment compatible with the project's dependencies

### 2. Clone the Repository

```bash
git clone https://github.com/jonesdev728/environmental-sound-recognition.git
cd environmental-sound-recognition
```

Replace the placeholder GitHub URL with the actual repository URL.

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Download the Dataset (for Training and Evaluation)

Download and extract UrbanSound8K from its official website.

Place the files in the following directory structure:

```text
data/
└── UrbanSound8K/
    ├── audio/
    │   ├── fold1/
    │   ├── ...
    │   └── fold10/
    └── metadata/
        └── UrbanSound8K.csv
```

The dataset is needed for training and evaluation. It is not required to classify uploaded audio when the trained model is already available.

### 6. Trained Model

The application expects the saved model at:

```text
models/environmental_sound_cnn.pth
```

Ensure this file exists before launching the application.

If the model is not included in the repository, it must be supplied separately or generated through training.

### 7. Run the Application

From the main project directory:

```bash
python -m streamlit run app.py
```

Streamlit should open the application in your browser, typically at:

http://localhost:8501

## How to Use the Application

1. Open the Streamlit application.
2. Upload a WAV, MP3, or FLAC audio recording.
3. Listen to the uploaded audio if desired.
4. Click **Classify Sound**.
5. View the predicted sound category and model confidence.
6. Review the prediction score chart for all categories.

The application analyzes the first four seconds of each recording.

## Training and Evaluation

To retrain the CNN using UrbanSound8K:

```bash
python -m src.train
```

To evaluate the trained model on the test dataset:

```bash
python -m src.evaluate
```

The training script saves the best model checkpoint to the `models` directory.

## Project Structure

```text
environmental-sound-recognition/
├── app.py
├── config.py
├── requirements.txt
├── requirements-lock.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── models/
│   └── environmental_sound_cnn.pth
└── data/
    └── UrbanSound8K/
```

## Known Limitations

- Some environmental sounds have similar acoustic patterns, leading to incorrect classifications.
- Sirens are more difficult for the model to recognize accurately.
- The model predicts one sound category per recording rather than identifying multiple overlapping sound sources.
- Predictions may be less reliable on recordings that differ substantially from the training dataset.
- The application analyzes only the first four seconds of uploaded audio.
- Confidence scores are model probabilities and are not guaranteed measures of correctness.

## Team Members

| Name | GitHub Username |
|---|---|
| Lance Jones | jonesdev728 |
