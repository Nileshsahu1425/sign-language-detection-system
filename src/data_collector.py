"""
Gesture Data Collector Utility via Webcam
Author: Nilesh Sahu
"""

import cv2
import os

def collect_samples(label_name, output_dir="data/raw", max_samples=200):
    os.makedirs(os.path.join(output_dir, label_name), exist_ok=True)
    cap = cv2.VideoCapture(0)
    count = 0
    collecting = False

    print(f"Press 's' to start capturing gesture for [{label_name}]. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        roi = frame[100:350, 100:350]
        
        cv2.rectangle(frame, (100, 100), (350, 350), (0, 255, 0), 2)
        status_text = f"Class: {label_name} | Captured: {count}/{max_samples}" if collecting else "Press 's' to Record"
        cv2.putText(frame, status_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if collecting and count < max_samples:
            save_path = os.path.join(output_dir, label_name, f"{label_name}_{count}.jpg")
            cv2.imwrite(save_path, roi)
            count += 1
            if count >= max_samples:
                print(f"Completed collection for class {label_name}")
                break

        cv2.imshow("Sign Language Data Collector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            collecting = True
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    import sys
    label = sys.argv[1] if len(sys.argv) > 1 else "A"
    collect_samples(label)
