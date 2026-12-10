
import os
import json
import cv2
import numpy as np
import mediapipe as mp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_FILE = os.path.join(BASE_DIR, "word_sign_samples.npz")
OUTPUT_FILE = os.path.join(BASE_DIR, "word_sign_samples_labeled.npz")
PROGRESS_FILE = os.path.join(BASE_DIR, "word_labels_progress.json")

W, H = 960, 600

mp_hands = mp.solutions.hands
CONNECTIONS = list(mp_hands.HAND_CONNECTIONS)


def render_hand(features, frame_no, sample_no, total):
    points = np.asarray(features).reshape(21, 3)

    canvas = np.full((H, W, 3), (24, 27, 35), dtype=np.uint8)

    # Fit the complete hand into the viewing area.
    xy = points[:, :2]
    min_xy = xy.min(axis=0)
    max_xy = xy.max(axis=0)
    centre = (min_xy + max_xy) / 2

    span = max(float(np.max(max_xy - min_xy)), 0.01)
    scale = min(340 / span, 2600)

    screen = []
    for x, y, z in points:
        sx = int(W / 2 + (x - centre[0]) * scale)
        sy = int(H / 2 + (y - centre[1]) * scale)
        screen.append((sx, sy))

    # Draw fingers and palm.
    for a, b in CONNECTIONS:
        cv2.line(canvas, screen[a], screen[b], (0, 210, 255), 5)

    for i, point in enumerate(screen):
        color = (0, 255, 120) if i == 0 else (255, 255, 255)
        cv2.circle(canvas, point, 8, color, -1)

    cv2.putText(
        canvas, f"SAMPLE {sample_no}/{total}",
        (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
        (0, 255, 120), 2
    )

    cv2.putText(
        canvas, f"FRAME {frame_no}/30",
        (25, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
        (255, 255, 255), 2
    )

    cv2.putText(
        canvas, "GREEN = WRIST | WHITE = FINGERS",
        (25, H - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
        (200, 200, 200), 1
    )

    return canvas


def main():
    if not os.path.exists(SOURCE_FILE):
        print("Original dataset not found.")
        return

    data = np.load(SOURCE_FILE, allow_pickle=True)
    X = data["X"]

    if X.ndim != 3 or X.shape[1:] != (30, 63):
        print("Unexpected dataset shape:", X.shape)
        return

    total = len(X)

    if os.path.exists(OUTPUT_FILE):
        print("Output already exists. Refusing to overwrite it.")
        return

    labels = [""] * total

    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            labels = json.load(f)

        if len(labels) != total:
            print("Progress file does not match dataset.")
            return

    print("\nSIGNBRIDGE AI - WORD LABEL RECOVERY")
    print("Watch each hand movement and enter its actual word.")
    print("Type ? to replay; Q to stop.\n")

    try:
        for i in range(total):
            if labels[i]:
                continue

            while True:
                for j, features in enumerate(X[i]):
                    frame = render_hand(
                        features, j + 1, i + 1, total
                    )
                    cv2.imshow("SIGNBRIDGE - Hand Movement", frame)

                    if cv2.waitKey(65) & 0xFF == ord("q"):
                        raise KeyboardInterrupt

                cv2.waitKey(350)

                word = input(
                    f"Word for sample {i + 1}/{total}: "
                ).strip().upper()

                if word == "Q":
                    raise KeyboardInterrupt

                if word == "?":
                    continue

                if not word or not all(
                    c.isalpha() or c.isspace() for c in word
                ):
                    print("Use letters and spaces only.")
                    continue

                labels[i] = " ".join(word.split())

                with open(PROGRESS_FILE, "w") as f:
                    json.dump(labels, f, indent=2)

                print("Saved:", labels[i])
                break

        np.savez_compressed(
            OUTPUT_FILE,
            X=X.astype(np.float32),
            y=np.asarray(labels, dtype=str)
        )

        print("\nSUCCESS! Labelled dataset created.")
        print(OUTPUT_FILE)

    except KeyboardInterrupt:
        print("\nStopped safely. Progress preserved.")

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
