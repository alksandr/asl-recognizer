# ASL Gesture Recognizer 🤟

[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-%E2%98%95-yellow?style=flat-square&logo=buy-me-a-coffee)](https://buymeacoffee.com/lesik7)

Real-time American Sign Language fingerspelling recognition on Raspberry Pi 4.

## Stack
- **MediaPipe** — hand landmark extraction (21 3D keypoints)
- **TFLite Gesture Classifier** — trained on landmark data
- **OpenCV** — webcam capture + visual overlay
- **pyttsx3 / espeak** — TTS output

## Phase 1 Scope
- 24 static ASL letters (A-Z, excluding J and Z which require motion)
- USB webcam input
- Spoken letter output with 1-second debounce

## Setup

### Raspberry Pi (arm64)
```bash
bash setup-pi.sh
```

### Desktop / Dev Machine
```bash
pip install -r requirements.txt
```

## Workflow

### 1. Collect Training Data
```bash
python collect_data.py
```
Captures ~100 images per letter into `dataset/<LETTER>/`.

### 2. Train the Model
```bash
python train.py
```
Outputs `asl_gesture_model.task` (MediaPipe Task format).

### 3. Run Real-Time Recognition
```bash
python recognize.py
```

## Dataset Tips
- Good lighting, plain background
- Vary hand distance (30-80cm from camera)
- Include multiple people if possible
- Always include a `NONE` folder for idle/non-sign frames
