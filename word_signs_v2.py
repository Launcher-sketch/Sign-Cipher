import os
import cv2
import time
import numpy as np
import mediapipe as mp
from collections import deque

from two_hand_features import extract_two_hand_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "word_sign_samples_v2.npz")

SEQUENCE_LENGTH = 30
CAM_WIDTH = 960
CAM_HEIGHT = 540
DISTANCE_THRESHOLD = 0.45

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def load_data():
    if os.path.exists(DATA_FILE):
        data = np.load(DATA_FILE, allow_pickle=True)
        return data["X"], data["y"]

    return (
        np.empty((0, SEQUENCE_LENGTH, 126), dtype=np.float32),
        np.empty((0,), dtype=str)
    )


def save_data(X, y):
    np.savez_compressed(DATA_FILE, X=X, y=y)


def predict_word(sequence, X, y):
    if len(X) == 0:
        return "NO TRAINING DATA", 0.0

    query = np.asarray(sequence, dtype=np.float32)

    distances = np.sqrt(
        np.mean(
            (X - query[np.newaxis, :, :]) ** 2,
            axis=(1, 2)
        )
    )

    nearest = np.argsort(distances)[:min(5, len(distances))]
    labels = y[nearest]

    values, counts = np.unique(labels, return_counts=True)
    best = values[np.argmax(counts)]

    best_distance = float(np.min(distances[nearest]))

    if best_distance > DISTANCE_THRESHOLD:
        return "UNCERTAIN", best_distance

    return str(best), best_distance


# ==========================================
# TWO-HAND WORD TRAINING
# ==========================================

def train_word_signs():

    X, y = load_data()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot access webcam!")
        return

    print("\nSIGNBRIDGE AI - V2 WORD TRAINING")
    print("Enter a word or phrase to train.")
    print("Choose 1 or 2 hands.")
    print("Press SPACE to start recording.")
    print("Press Q to quit.")

    try:
        with mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        ) as hands:

            while True:

                label = input("\nEnter word/phrase (or Q to exit): ").strip().upper()

                if label == "Q":
                    break

                if not label:
                    print("Please enter a valid label.")
                    continue

                hand_choice = input("Number of hands (1 or 2): ").strip()

                if hand_choice not in ("1", "2"):
                    print("Choose 1 or 2.")
                    continue

                expected_hands = int(hand_choice)
                samples = []
                recording = False
                cancelled = False

                print("\nShow the sign for:", label)
                print("Press SPACE in the camera window to record.")

                while True:

                    success, frame = cap.read()

                    if not success:
                        break

                    frame = cv2.flip(frame, 1)
                    frame = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = hands.process(rgb)

                    count = len(results.multi_hand_landmarks or [])

                    if results.multi_hand_landmarks:
                        for hand in results.multi_hand_landmarks:
                            mp_draw.draw_landmarks(
                                frame, hand, mp_hands.HAND_CONNECTIONS
                            )

                    if recording:

                        if count == expected_hands:
                            features = extract_two_hand_features(results)
                            samples.append(features)

                        else:
                            # Restart the sequence if the required
                            # number of hands is no longer visible.
                            samples.clear()

                        status = f"RECORDING: {len(samples)}/{SEQUENCE_LENGTH}"

                    else:
                        status = f"TRAIN: {label} | REQUIRED HANDS: {expected_hands}"

                    cv2.rectangle(frame, (0, 0), (CAM_WIDTH, 110), (25, 25, 25), -1)

                    cv2.putText(
                        frame, status, (15, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2
                    )

                    cv2.putText(
                        frame, f"HANDS DETECTED: {count}/2",
                        (15, 85), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2
                    )

                    cv2.imshow("SIGNBRIDGE AI - V2 WORD TRAINING", frame)

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q") or key == 27:
                        cancelled = True
                        break

                    if not recording and key == 32:
                        samples.clear()
                        recording = True
                        print("Recording started...")

                    if len(samples) >= SEQUENCE_LENGTH:
                        break

                if cancelled:
                    break

                if len(samples) == SEQUENCE_LENGTH:

                    sample = np.array(samples, dtype=np.float32)

                    X = np.concatenate(
                        [X, sample[np.newaxis, :, :]],
                        axis=0
                    )

                    y = np.concatenate(
                        [y, np.array([label])]
                    )

                    save_data(X, y)

                    print(f"SUCCESS: {label} saved!")
                    print("Total word samples:", len(X))

                else:
                    print("Recording cancelled. Sample not saved.")

                again = input("Train another sample? (y/n): ").strip().lower()

                if again != "y":
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nWord training session finished.")
    print("Dataset:", DATA_FILE)


# ==========================================
# TWO-HAND WORD RECOGNITION
# ==========================================

def recognize_word_signs():

    X, y = load_data()

    if len(X) == 0:
        print("No V2 word samples found. Train some signs first.")
        return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot access webcam!")
        return

    sequence = deque(maxlen=SEQUENCE_LENGTH)

    prediction = "WAITING..."
    sentence = ""
    had_hand = False
    last_prediction = "UNCERTAIN"
    last_print_time = 0

    print("\nSIGNBRIDGE AI - V2 WORD RECOGNITION")
    print("Show a trained word sign.")
    print("Remove your hands between signs.")
    print("C = Clear sentence | Q = Quit")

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
                frame = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)

                count = len(results.multi_hand_landmarks or [])

                if count > 0:

                    had_hand = True

                    for hand in results.multi_hand_landmarks:
                        mp_draw.draw_landmarks(
                            frame, hand, mp_hands.HAND_CONNECTIONS
                        )

                    features = extract_two_hand_features(results)
                    sequence.append(features)

                    if len(sequence) == SEQUENCE_LENGTH:

                        prediction, distance = predict_word(
                            np.array(sequence), X, y
                        )

                        if prediction != "UNCERTAIN":

                            now = time.time()

                            if (
                                prediction != last_prediction
                                or now - last_print_time > 2
                            ):
                                print("Recognised:", prediction)
                                last_prediction = prediction
                                last_print_time = now

                else:

                    if had_hand:

                        if (
                            len(sequence) == SEQUENCE_LENGTH
                            and prediction not in (
                                "UNCERTAIN",
                                "WAITING...",
                                "NO TRAINING DATA"
                            )
                        ):
                            sentence = (sentence + " " + prediction).strip()

                        sequence.clear()
                        prediction = "WAITING..."
                        last_prediction = "UNCERTAIN"
                        had_hand = False

                cv2.rectangle(
                    frame, (0, 0), (CAM_WIDTH, 145),
                    (25, 25, 25), -1
                )

                cv2.putText(
                    frame, "SIGNBRIDGE AI - V2 WORD RECOGNITION",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2
                )

                cv2.putText(
                    frame, f"WORD: {prediction}",
                    (15, 80), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0) if prediction != "UNCERTAIN"
                    else (0, 0, 255),
                    2
                )

                cv2.putText(
                    frame, f"SENTENCE: {sentence[-55:]}",
                    (15, 120), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 255, 255), 2
                )

                cv2.putText(
                    frame, f"HANDS: {count}/2",
                    (15, CAM_HEIGHT - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2
                )

                cv2.imshow(
                    "SIGNBRIDGE AI - V2 WORD RECOGNITION",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27:
                    break

                elif key == ord("c"):
                    sentence = ""

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nRecognised sentence:", sentence)


# ==========================================
# STANDALONE MENU
# ==========================================

def main():

    while True:

        print("\n========================================")
        print("       SIGNBRIDGE AI - WORD V2")
        print("========================================")
        print("1. Train Word Signs (1 or 2 Hands)")
        print("2. Live Word Recognition")
        print("3. Exit")

        choice = input("\nChoose: ").strip()

        if choice == "1":
            train_word_signs()

        elif choice == "2":
            recognize_word_signs()

        elif choice == "3":
            print("Exiting Word V2.")
            break

        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()
