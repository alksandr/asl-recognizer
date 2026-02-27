"""
recognize.py — Real-time ASL gesture recognition with TTS output.

Usage:
  python recognize.py --model asl_gesture_model.task
"""

import cv2
import time
import argparse
import pyttsx3
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ── Config ──────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.80   # Only act if confidence >= 80%
HOLD_DURATION = 1.0           # Seconds a sign must be held before speaking
COOLDOWN = 2.0                # Seconds between spoken letters (avoid repeats)
MODEL_PATH = "asl_gesture_model.task"

# ── TTS ──────────────────────────────────────────────────────────────────────
tts = pyttsx3.init()
tts.setProperty("rate", 150)

def speak(text: str):
    print(f"[TTS] Speaking: {text}")
    tts.say(text)
    tts.runAndWait()


# ── Main ─────────────────────────────────────────────────────────────────────
def run(model_path: str):
    # Load gesture recognizer
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.GestureRecognizerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
    )
    recognizer = mp_vision.GestureRecognizer.create_from_options(options)

    # Hand landmark drawing utils
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # State tracking
    current_letter = None
    hold_start = None
    last_spoken_time = 0
    last_spoken_letter = None

    print("[INFO] Starting recognition. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp_ms = int(time.time() * 1000)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        result = recognizer.recognize_for_video(mp_image, timestamp_ms)

        detected_letter = None
        confidence = 0.0

        if result.gestures and result.hand_landmarks:
            gesture = result.gestures[0][0]
            name = gesture.category_name
            confidence = gesture.score

            # Draw landmarks
            for hand_landmark in result.hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    mp.framework.formats.landmark_pb2.NormalizedLandmarkList(
                        landmark=[mp.framework.formats.landmark_pb2.NormalizedLandmark(
                            x=lm.x, y=lm.y, z=lm.z) for lm in hand_landmark]
                    ),
                    mp_hands.HAND_CONNECTIONS
                )

            if confidence >= CONFIDENCE_THRESHOLD and name != "NONE":
                detected_letter = name

        # ── Hold logic ──
        now = time.time()
        if detected_letter:
            if detected_letter != current_letter:
                current_letter = detected_letter
                hold_start = now
            elif now - hold_start >= HOLD_DURATION:
                # Check cooldown
                if (now - last_spoken_time >= COOLDOWN or
                        detected_letter != last_spoken_letter):
                    speak(detected_letter)
                    last_spoken_time = now
                    last_spoken_letter = detected_letter
                    hold_start = now  # reset so it doesn't fire again immediately
        else:
            current_letter = None
            hold_start = None

        # ── Overlay ──
        if detected_letter:
            hold_progress = min(1.0, (now - hold_start) / HOLD_DURATION) if hold_start else 0
            bar_width = int(200 * hold_progress)
            cv2.rectangle(frame, (10, 80), (10 + bar_width, 100), (0, 255, 100), -1)
            cv2.rectangle(frame, (10, 80), (210, 100), (255, 255, 255), 2)
            cv2.putText(frame, f"{detected_letter}  {confidence:.0%}",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        else:
            cv2.putText(frame, "...",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 100, 100), 2)

        cv2.putText(frame, "Q=quit", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        cv2.imshow("ASL Recognizer", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_PATH, help="Path to .task model file")
    args = parser.parse_args()
    run(args.model)
