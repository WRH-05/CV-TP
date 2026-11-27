import argparse
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Suivi de points Harris par Lucas-Kanade.")
    parser.add_argument("--display", action="store_true", help="Afficher le suivi dans une fenêtre OpenCV.")
    args = parser.parse_args()

    video_path = BASE_DIR / "cars.mp4"
    cap = cv2.VideoCapture(str(video_path))
    ret, old_frame = cap.read()
    if not ret or old_frame is None:
        cap.release()
        raise FileNotFoundError(f"Impossible de lire la vidéo : {video_path}")

    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    harris = cv2.cornerHarris(np.float32(old_gray), 2, 3, 0.04)
    points = np.argwhere(harris > 0.2 * harris.max())
    p0 = np.float32(np.flip(points, axis=1)).reshape(-1, 1, 2)

    lk_params = {
        "winSize": (15, 15),
        "maxLevel": 2,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    }
    mask = np.zeros_like(old_frame)
    last_frame = old_frame.copy()

    while True:
        ret, frame = cap.read()
        if not ret or len(p0) == 0:
            break
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)
        if p1 is None or st is None:
            break

        good_new = p1[st == 1]
        good_old = p0[st == 1]
        for new, old in zip(good_new, good_old):
            x_new, y_new = new.ravel()
            x_old, y_old = old.ravel()
            mask = cv2.line(mask, (int(x_new), int(y_new)), (int(x_old), int(y_old)), (0, 255, 0), 2)
            frame = cv2.circle(frame, (int(x_new), int(y_new)), 5, (0, 0, 255), -1)

        last_frame = cv2.add(frame, mask)
        if args.display:
            cv2.imshow("Tracking Harris + Optical Flow", last_frame)
        old_gray = frame_gray
        p0 = good_new.reshape(-1, 1, 2)
        if args.display and cv2.waitKey(30) & 0xFF == 27:
            break

    cap.release()
    output_path = BASE_DIR / "part4_tracking.png"
    if not cv2.imwrite(str(output_path), last_frame):
        raise OSError(f"Impossible d'enregistrer le résultat : {output_path}")
    print(f"Résultat enregistré dans : {output_path}")
    if args.display:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
