"""
Sign Language Model Training Pipeline
Author: Nilesh Sahu
"""

import os
import json
import matplotlib.pyplot as plt
import tensorflow as tf
from cnn_model import build_sign_language_model

def train(data_dir="data/processed", epochs=25, batch_size=32):
    print("Preparing training pipeline...")
    with open("models/gesture_classes.json", "r") as f:
        classes = json.load(f)

    model = build_sign_language_model(input_shape=(64, 64, 1), num_classes=len(classes))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5),
        tf.keras.callbacks.ModelCheckpoint("models/best_sign_model.keras", save_best_only=True)
    ]

    print(f"Model initialized for {len(classes)} classes.")
    print("Run with live dataset generator to train weights.")

if __name__ == "__main__":
    train()
