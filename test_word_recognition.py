
import os
import cv2
import numpy as np
import mediapipe as mp
from collections import deque

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "word_sign_samples_labeled.npz")

W, H = 960, 540
SEQUENCE_LENGTH = 30

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def extract_features(hand):
    points = np.array(
        [[p.x, p.y, p.z] for p in hand.landmark],
        dtype=np.float32
    )
    points -= points[0]
    scale = np.max(np.abs(points[:, :2]))
    if scale > 0:
        points /= scale
    return points.flatten()


def main():
    if not os.path.exists(DATA):
        print("Labelled word dataset not found.")
        return

    data = np.load(DATA)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(str)

    print("\nTRAINED WORDS:")
    for word, count in zip(*np.unique(y, return_counts=True)):
        print(f"{word}: {count} sample(s)")

    print("\nTotal sequences:", len(X))

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    sequence = deque(maxlen=SEQUENCE_LENGTH)

    try:
        with mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        ) as hands:

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                frame = cv2.resize(frame, (W, H))

                results = hands.process(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                )

                best_word = "NO HAND"
                best_distance = 999.0

                if results.multi_hand_landmarks:
                    hand = results.multi_hand_landmarks[0]

                    mp_draw.draw_landmarks(
                        frame, hand, mp_hands.HAND_CONNECTIONS
                    )

                    sequence.append(extract_features(hand))

                    if len(sequence) == SEQUENCE_LENGTH:
                        current = np.array(sequence)

                        distances = np.mean(
                            np.abs(X - current[np.newaxis, :, :]),
                            axis=(1, 2)
                        )

                        index = int(np.argmin(distances))
                        best_word = y[index]
                        best_distance = float(distances[index])

                else:
                    sequence.clear()

                cv2.rectangle(
                    frame, (0, 0), (W, 115), (25, 25, 25), -1
                )

                cv2.putText(
                    frame,
                    "WORD MODEL DIAGNOSTIC - LETTER MODEL DISABLED",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 255, 180), 2
                )

                cv2.putText(
                    frame,
                    f"BEST MATCH: {best_word}",
                    (15, 70), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2
                )

                cv2.putText(
                    frame,
                    f"DISTANCE: {best_distance:.4f}",
                    (15, 105), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 255, 255), 2
                )

                cv2.imshow("SIGNBRIDGE WORD TEST", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
