import os
import cv2
import mediapipe as mp
import numpy as np
import string

from two_hand_features import extract_two_hand_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "isl_samples_v2.npz")

SAMPLES_PER_LETTER = 30

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def load_dataset():
    if os.path.exists(DATA_FILE):
        data = np.load(DATA_FILE, allow_pickle=True)
        return data["X"], data["y"]

    return (
        np.empty((0, 126), dtype=np.float32),
        np.empty((0,), dtype="<U1")
    )


def save_dataset(X, y):
    np.savez_compressed(DATA_FILE, X=X, y=y)


def train():
    X, y = load_dataset()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Webcam unavailable!")
        return

    print("\nSIGNBRIDGE AI - TWO HAND ALPHABET TRAINING")
    print("A-Z alphabet training")
    print("Choose 1 or 2 hands for each letter.")
    print("SPACE = Start recording")
    print("Q = Exit")

    try:
        with mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        ) as hands:

            for letter in string.ascii_uppercase:

                expected_hands = None
                recording = False
                samples = []

                while True:
                    success, frame = cap.read()

                    if not success:
                        break

                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = hands.process(rgb)

                    count = len(results.multi_hand_landmarks or [])

                    if results.multi_hand_landmarks:
                        for hand in results.multi_hand_landmarks:
                            mp_draw.draw_landmarks(
                                frame,
                                hand,
                                mp_hands.HAND_CONNECTIONS
                            )

                    if not recording:
                        cv2.putText(
                            frame, f"TRAIN LETTER: {letter}",
                            (20, 45), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 255, 255), 2
                        )

                        cv2.putText(
                            frame, "Press 1 or 2 to select hands",
                            (20, 90), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2
                        )

                        cv2.putText(
                            frame, "Press SPACE to record",
                            (20, 130), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2
                        )

                        if expected_hands:
                            cv2.putText(
                                frame,
                                f"Selected hands: {expected_hands}",
                                (20, 180),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 255, 0), 2
                            )

                    else:
                        if count == expected_hands:
                            features = extract_two_hand_features(results)
                            samples.append(features)

                        cv2.putText(
                            frame,
                            f"RECORDING: {len(samples)}/{SAMPLES_PER_LETTER}",
                            (20, 45), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (0, 255, 0), 2
                        )

                        cv2.putText(
                            frame,
                            f"Show exactly {expected_hands} hand(s)",
                            (20, 90), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2
                        )

                        if len(samples) >= SAMPLES_PER_LETTER:
                            break

                    cv2.putText(
                        frame, f"HANDS DETECTED: {count}/2",
                        (20, frame.shape[0] - 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2
                    )

                    cv2.imshow(
                        "SIGNBRIDGE AI - ALPHABET V2 TRAINING",
                        frame
                    )

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q") or key == 27:
                        return

                    if not recording:
                        if key == ord("1"):
                            expected_hands = 1
                        elif key == ord("2"):
                            expected_hands = 2
                        elif key == 32 and expected_hands:
                            samples = []
                            recording = True

                if len(samples) == SAMPLES_PER_LETTER:
                    new_X = np.array(samples, dtype=np.float32)
                    new_y = np.array(
                        [letter] * len(samples)
                    )

                    X = np.concatenate((X, new_X), axis=0)
                    y = np.concatenate((y, new_y), axis=0)

                    save_dataset(X, y)

                    print(
                        f"{letter}: saved {len(samples)} samples"
                    )

                else:
                    print(f"{letter}: incomplete, not saved")
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nAlphabet training session finished.")
    print("Dataset:", DATA_FILE)
    print("Total samples:", len(X))


if __name__ == "__main__":
    train()
