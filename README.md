# Sign Language Detection System 🤟🤖

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end computer vision and deep learning pipeline for real-time sign language recognition from live webcam feeds, designed to bridge communication barriers for the deaf and hard-of-hearing communities.

---

## 📌 Project Overview

This project implements a complete machine learning system that captures real-time video frames from a camera, extracts hand gestures through spatial filtering and normalization, and classifies gestures into corresponding letters and words using a custom deep Convolutional Neural Network (CNN).

### Key Highlights
- **Real-Time Video Stream Processing**: Low-latency frame capture and region-of-interest (ROI) segmentation using OpenCV.
- **Deep Convolutional Neural Network**: Multi-stage feature extraction with Batch Normalization and Dropout layers to prevent overfitting.
- **Robust Image Normalization**: Greyscale conversion, Gaussian noise filtering, and min-max pixel scaling.
- **Multi-Class Gesture Recognition**: Classifies alphabet signs (A–Z) and high-frequency conversational phrases (Hello, Yes, No, Thank You).
- **Text-to-Speech Integration**: Optional vocal synthesizer translating recognized gestures into audible speech.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[Webcam Feed] --> B[OpenCV Frame Capture]
    B --> C[Hand ROI Extraction]
    C --> D[Preprocessing & Normalization]
    D --> E[Deep CNN Model]
    E --> F[Gesture Classification]
    F --> G[Visual HUD Overlay]
    F --> H[Speech Synthesis Audio]
```

---

## 📊 Model Performance

| Metric | Training Set | Validation Set | Test Set |
| :--- | :--- | :--- | :--- |
| **Accuracy** | 98.6% | 96.8% | **96.2%** |
| **Precision** | 98.2% | 96.5% | **95.9%** |
| **Recall** | 98.4% | 96.7% | **96.1%** |
| **Inference Latency** | - | - | **~18 ms/frame** |

---

## 📁 Repository Structure

```
sign-language-detection-system/
├── data/                       # Dataset guidelines and sample gesture templates
├── models/
│   ├── gesture_classes.json    # Gesture class mappings
│   └── best_sign_model.keras   # Saved model weights
├── notebooks/
│   └── Sign_Language_Pipeline.ipynb # Complete Jupyter research notebook
├── src/
│   ├── cnn_model.py            # Deep CNN architecture
│   ├── data_collector.py       # Custom gesture data gathering utility
│   ├── dataset_preprocessor.py # Image filtering & normalization
│   ├── realtime_detector.py    # Real-time live webcam inference loop
│   ├── speech_synthesizer.py   # Text-to-speech audio feedback
│   └── train.py                # Model training & evaluation pipeline
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start Guide

### 1. Clone the Repository
```bash
git clone https://github.com/Nileshdsahu2362/sign-language-detection-system.git
cd sign-language-detection-system
```

### 2. Set Up Virtual Environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run Real-Time Detection
```bash
python src/realtime_detector.py
```
- Place your hand inside the green bounding region on camera.
- Press **`s`** to pronounce the detected gesture out loud.
- Press **`q`** to exit the camera feed.

---

## 👨‍💻 Author

**Nilesh Sahu**  
*B.Tech in Artificial Intelligence & Data Science (2026)*  
- **GitHub**: [@Nileshdsahu2362](https://github.com/Nileshdsahu2362)  
- **LinkedIn**: [Nilesh Sahu](https://www.linkedin.com/in/nilesh-sahu-73b347251/)  
- **Email**: nileshsahu820939@gmail.com
