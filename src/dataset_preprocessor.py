"""
Dataset Preprocessing and Image Normalization
Author: Nilesh Sahu
"""

import cv2
import numpy as np

def preprocess_frame(frame, target_size=(64, 64), grayscale=True):
    """
    Standardizes input frame for CNN inference.
    Applies Gaussian blurring, optional skin thresholding, and min-max normalization.
    """
    if grayscale:
        if len(frame.shape) == 3:
            processed = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            processed = frame
        processed = cv2.GaussianBlur(processed, (5, 5), 0)
        processed = cv2.resize(processed, target_size)
        normalized = processed.astype(np.float32) / 255.0
        return np.expand_dims(normalized, axis=-1)
    else:
        processed = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        processed = cv2.resize(processed, target_size)
        normalized = processed.astype(np.float32) / 255.0
        return normalized

def extract_hand_roi(frame, bbox=(100, 100, 300, 300)):
    """
    Extracts the Region of Interest (ROI) containing the hand gesture.
    """
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return frame[y1:y2, x1:x2]
