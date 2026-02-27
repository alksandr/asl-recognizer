#!/bin/bash
# setup-pi.sh — Install ASL Recognizer dependencies on Raspberry Pi 4 (arm64)
set -e

echo "=== ASL Recognizer Pi Setup ==="
echo "Updating system packages..."
sudo apt-get update -qq

echo "Installing system dependencies..."
sudo apt-get install -y \
  python3-pip \
  python3-venv \
  libatlas-base-dev \
  libhdf5-dev \
  libopencv-dev \
  python3-opencv \
  espeak \
  espeak-data \
  libespeak-dev \
  ffmpeg \
  libsm6 \
  libxext6

echo "Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing Python packages (inference only — no training)..."
pip install \
  mediapipe \
  opencv-python \
  numpy \
  pyttsx3

echo ""
echo "=== Setup Complete ==="
echo ""
echo "To run:"
echo "  source venv/bin/activate"
echo "  python recognize.py --model asl_gesture_model.task"
echo ""
echo "NOTE: Training is done on a desktop/Colab, not on the Pi."
echo "Copy your trained 'asl_gesture_model.task' to this directory before running."
