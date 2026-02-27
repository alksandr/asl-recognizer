"""
train.py — Train ASL gesture classifier using MediaPipe Model Maker.

Requires: mediapipe-model-maker, tensorflow
Run on desktop/Colab (NOT on Pi — too slow for training).

Usage:
  python train.py
"""

import os

# MediaPipe Model Maker for gesture recognition
from mediapipe_model_maker import gesture_recognizer

DATASET_DIR = "dataset"
OUTPUT_MODEL = "asl_gesture_model.task"
EXPORT_DIR = "exported_model"


def main():
    print("[INFO] Loading dataset from:", DATASET_DIR)

    # Verify dataset structure
    labels = sorted([d for d in os.listdir(DATASET_DIR)
                     if os.path.isdir(os.path.join(DATASET_DIR, d))])
    print(f"[INFO] Found {len(labels)} classes: {labels}")

    if len(labels) < 2:
        print("[ERROR] Need at least 2 classes in dataset/")
        return

    # Load dataset
    data = gesture_recognizer.Dataset.from_folder(
        dirname=DATASET_DIR,
        hparams=gesture_recognizer.HandDataPreprocessingParams()
    )

    # Split 80/20 train/validation
    train_data, rest_data = data.split(0.8)
    validation_data, test_data = rest_data.split(0.5)

    print(f"[INFO] Train: {len(train_data)}, Val: {len(validation_data)}, Test: {len(test_data)}")

    # Training hyperparameters
    hparams = gesture_recognizer.HParams(
        export_dir=EXPORT_DIR,
        epochs=50,
        batch_size=2,
        learning_rate=0.001,
    )
    model_options = gesture_recognizer.ModelOptions()
    options = gesture_recognizer.GestureRecognizerOptions(
        model_options=model_options,
        hparams=hparams
    )

    # Train
    print("[INFO] Training...")
    model = gesture_recognizer.GestureRecognizer.create(
        train_data=train_data,
        validation_data=validation_data,
        options=options,
    )

    # Evaluate
    loss, acc = model.evaluate(test_data, batch_size=1)
    print(f"\n[RESULT] Test accuracy: {acc:.1%}  |  Loss: {loss:.4f}")

    # Export
    model.export_model()
    exported_path = os.path.join(EXPORT_DIR, "gesture_recognizer.task")
    print(f"\n[DONE] Model saved to: {exported_path}")
    print(f"[INFO] Copy this file to your Pi as '{OUTPUT_MODEL}'")


if __name__ == "__main__":
    main()
