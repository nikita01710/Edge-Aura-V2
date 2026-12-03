# 🔊 Edge-Aura V2
### Environmental Sound Classification using YAMNet and SVM

## 📌 Project Overview

Edge-Aura V2 is an environmental sound classification system that identifies everyday sounds from uploaded audio files or microphone recordings.

The system uses a pretrained **YAMNet model** for audio feature extraction and a **Support Vector Machine (SVM)** classifier to recognize different environmental sound categories.

## ✨ Features

- Upload audio files for classification.
- Record audio directly using a microphone.
- Identify 8 environmental sound categories.
- Display the predicted category and top 3 prediction scores.
- Maintain a history of previous detections.
- Download detection history as a CSV file.
- Simple and interactive Streamlit interface.

## 🎯 Supported Sound Categories

The model classifies audio into the following categories:

1. Car Horn
2. Clock Alarm
3. Crying Baby
4. Dog
5. Wooden Door Knock
6. Footsteps
7. Glass Breaking
8. Siren

## 🧠 Model Architecture

Edge-Aura V2 combines transfer learning with traditional machine learning.

### 1. Audio Preprocessing
- Audio is converted into mono format.
- Sampling rate is standardized to 16 kHz.
- Audio is prepared for feature extraction.

### 2. Feature Extraction using YAMNet

YAMNet is a pretrained deep learning model for audio event classification. It extracts 1,024-dimensional embeddings from audio frames.

### 3. Feature Aggregation

To generate a fixed-length representation for each recording:

- Mean of embeddings: 1,024 features.
- Standard deviation of embeddings: 1,024 features.

Both are concatenated to form a **2,048-dimensional feature vector**.

### 4. Classification using SVM

The extracted feature vector is passed to a Support Vector Machine (SVM) classifier, which predicts one of the eight environmental sound categories.

## 📊 Model Performance

Evaluation on the held-out ESC-50 test fold:

| Metric | Result |
|---|---:|
| Accuracy | 95.31% |
| Macro F1-score | 95.14% |
| Feature Dimensions | 2,048 |
| Number of Classes | 8 |

*Note: These results are based on the selected ESC-50 dataset split. Real-world recordings may produce different results.*

## 🛠️ Technologies Used

- Python
- TensorFlow
- TensorFlow Hub
- YAMNet
- Scikit-learn
- Support Vector Machine (SVM)
- Librosa
- NumPy
- Pandas
- Streamlit

## 📁 Project Structure

```text
Edge-Aura-V2/
│
├── app_v2.py
├── edge_aura_v2.pkl
├── requirements.txt
├── README.md
│
└── screenshots/
    ├── homepage.png
    └── prediction.png
```

## 💻 Installation and Setup

Follow these steps to run Edge-Aura V2 on your laptop.

### Prerequisites
- Python 3.13
- Git
- Internet connection for the initial YAMNet download

### Step 1: Clone the repository

```bash
git clone https://github.com/nikita01710/Edge-Aura-V2.git
```

### Step 2: Navigate to the project folder

```bash
cd Edge-Aura-V2
```

### Step 3: Install the required dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Run the application

```bash
python -m streamlit run app_v2.py
```

The application will open in your default web browser.

**Note:** An internet connection is required during the first execution to download the pretrained YAMNet model from TensorFlow Hub.

## 📸 Application Screenshots

### Application Interface

![Edge-Aura V2 Homepage](screenshots/homepage.png)

### Sound Classification Result

![Edge-Aura V2 Prediction](screenshots/prediction.png)

## 📚 Dataset

The project uses the **ESC-50 Environmental Sound Classification Dataset**, a collection of environmental audio recordings.

A selected subset containing eight sound categories is used for model training and evaluation.

Dataset: [ESC-50 on GitHub](https://github.com/karolpiczak/ESC-50)

## 🔮 Future Scope

- Improve classification performance on real-world audio recordings.
- Expand the number of supported environmental sound categories.
- Optimize the model for faster inference.
- Explore real-time environmental sound monitoring.

## 👩‍💻 Project Information

**Project Name:** Edge-Aura V2  
**Domain:** Artificial Intelligence and Machine Learning  
**Application:** Environmental Sound Classification  
**Interface:** Streamlit  
**Model:** YAMNet + SVM
