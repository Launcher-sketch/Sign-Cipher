import os
import time
import cv2
import mediapipe as mp
import numpy as np

from two_hand_features import extract_two_hand_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "isl_samples_v2.npz")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

DISTANCE_THRESHOLD = 1.5
STABLE_FRAMES = 12
COOLDOWN = 1.2


def predict_letter(features, X, y):

    distances = np.linalg.norm(X - features, axis=1)

    k = min(5, len(distances))
    nearest = np.argsort(distances)[:k]

    labels = y[nearest]
    values, counts = np.unique(labels, return_counts=True)

    best = values[np.argmax(counts)]
    confidence = np.max(counts) / k
    best_distance = float(distances[nearest[0]])

    if best_distance > DISTANCE_THRESHOLD or confidence < 0.4:
        return "UNKNOWN", confidence

    return str(best), confidence


def main():

    if not os.path.exists(DATA_FILE):
        print("V2 alphabet dataset not found.")
        return

    data = np.load(DATA_FILE, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"]

    if X.ndim != 2 or X.shape[1] != 126:
        print("Invalid V2 dataset format:", X.shape)
        return

    if len(X) == 0:
        print("No training samples found.")
        return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot access webcam!")
        return

    sentence = ""
    current = "WAITING..."
    previous = None
    stable_frames = 0
    last_added = 0

    print("\nSIGNBRIDGE AI - V2 ALPHABET RECOGNITION")
    print("Show a trained alphabet sign.")
    print("Hold it steadily to add a letter.")
    print("SPACE = Space")
    print("BACKSPACE = Delete")
    print("C = Clear sentence")
    print("Q = Quit")

    try:

        with mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        ) as hands:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                results = hands.process(rgb)

                count = len(results.multi_hand_landmarks or [])
                print("HANDS DETECTED:", count, end="\r")
                if results.multi_hand_landmarks:

                    for hand in results.multi_hand_landmarks:
                        mp_draw.draw_landmarks(
                            frame,
                            hand,
                            mp_hands.HAND_CONNECTIONS
                        )

                    features = extract_two_hand_features(results)

                    current, confidence = predict_letter(
                        features, X, y
                    )

                    if current == previous and current != "UNKNOWN":
                        stable_frames += 1
                    else:
                        stable_frames = 0

                    previous = current

                    if (
                        stable_frames >= STABLE_FRAMES
                        and time.time() - last_added > COOLDOWN
                    ):
                        sentence += current
                        last_added = time.time()
                        stable_frames = 0
                        print("Recognised:", current)

                else:

                    current = "WAITING..."
                    previous = None
                    stable_frames = 0

                cv2.rectangle(
                    frame,
                    (0, 0),
                    (frame.shape[1], 145),
                    (25, 25, 25),
                    -1
                )

                cv2.putText(
                    frame,
                    "SIGNBRIDGE AI - ALPHABET V2",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"GESTURE: {current}",
                    (15, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0) if current != "UNKNOWN"
                    else (0, 0, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"ENGLISH: {sentence[-45:]}",
                    (15, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"HANDS: {count}/2",
                    (15, frame.shape[0] - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(
                    "SIGNBRIDGE AI - V2 ALPHABET RECOGNITION",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27:
                    break

                elif key == 32:
                    sentence += " "

                elif key in (8, 127):
                    sentence = sentence[:-1]

                elif key == ord("c"):
                    sentence = ""

    finally:

        cap.release()
        cv2.destroyAllWindows()

    print("\nRecognised text:", sentence)


if __name__ == "__main__":
    main()
    