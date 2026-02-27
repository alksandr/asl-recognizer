"""
collect_data.py — Capture training images for ASL gesture recognizer.

Usage:
  python collect_data.py --letter A --count 100
  python collect_data.py --letter NONE --count 100  # idle/no-sign frames

Press SPACE to capture, Q to quit.
"""

import cv2
import os
import argparse
import time

DATASET_DIR = "dataset"

def collect(letter: str, count: int):
    letter = letter.upper()
    save_dir = os.path.join(DATASET_DIR, letter)
    os.makedirs(save_dir, exist_ok=True)

    existing = len([f for f in os.listdir(save_dir) if f.endswith(".jpg")])
    print(f"[INFO] Saving to: {save_dir} (existing: {existing})")
    print(f"[INFO] Target: {count} new images")
    print("[INFO] Press SPACE to capture, Q to quit\n")

    cap = cv2.VideoCapture(0)
    captured = 0

    while captured < count:
        ret, frame = cap.read()
        if not ret:
            break

        remaining = count - captured
        cv2.putText(frame, f"Letter: {letter} | Captured: {captured}/{count}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, "SPACE=capture  Q=quit",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow("Collect ASL Data", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            filename = os.path.join(save_dir, f"{letter}_{existing + captured:04d}.jpg")
            cv2.imwrite(filename, frame)
            captured += 1
            print(f"  Saved: {filename}")
        elif key == ord('q'):
            print("[INFO] Quit early.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE] Captured {captured} images for '{letter}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--letter", required=True, help="ASL letter or NONE")
    parser.add_argument("--count", type=int, default=100, help="Number of images to capture")
    args = parser.parse_args()
    collect(args.letter, args.count)
