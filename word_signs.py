
import cv2
import mediapipe as mp
import numpy as np
import os
import time
from collections import deque

# ==========================================
# SIGNBRIDGE AI - WORD SIGN RECOGNITION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "word_sign_samples.npz")

SEQUENCE_LENGTH = 30
CAM_WIDTH = 960
CAM_HEIGHT = 540

# Average per-coordinate distance threshold.
# Tune this after testing real training examples.
DISTANCE_THRESHOLD = 0.45

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def extract_features(hand):

    points = np.array(
        [[p.x, p.y, p.z] for p in hand.landmark],
        dtype=np.float32
    )

    # Normalize around wrist
    points -= points[0]

    scale = np.max(np.abs(points[:, :2]))

    if scale > 0:
        points /= scale

    return points.flatten()


def load_data():

    if not os.path.exists(DATA_FILE):
        return (
            np.empty((0, SEQUENCE_LENGTH, 63), dtype=np.float32),
            np.empty((0,), dtype=str)
        )

    data = np.load(DATA_FILE, allow_pickle=True)

    return data["X"], data["y"]


def save_data(X, y):

    np.savez_compressed(
        DATA_FILE,
        X=X,
        y=y
    )


def draw_text(frame, text, color=(0, 255, 0)):

    cv2.rectangle(
        frame,
        (0, 0),
        (CAM_WIDTH, 65),
        (25, 25, 25),
        -1
    )

    cv2.putText(
        frame,
        text,
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )


# ==========================================
# TRAIN WORD SIGNS
# ==========================================

def train_word_signs():

    X, y = load_data()

    print("\n================================")
    print(" SIGN CIPHER WORD TRAINING")
    print("================================")
    print("Record each word at least 5 times.")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Webcam unavailable.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    try:

        with mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        ) as hands:

            while True:

                word = input(
                    "\nEnter word to train (or Q to exit): "
                ).strip().upper()

                if word == "Q":
                    break

                if not word or not all(
                    c.isalpha() or c.isspace() for c in word
                ):
                    print("Use letters and spaces only.")
                    continue

                existing_count = int(np.sum(y == word))
                replace_existing = False

                if existing_count > 0:
                    print(
                        f"\n{word} already has "
                        f"{existing_count} recordings."
                    )

                    answer = input(
                        "Replace old recordings? (Y/N): "
                    ).strip().upper()

                    replace_existing = answer == "Y"

                    if replace_existing:
                        print(
                            "Old recordings will be replaced "
                            "when your first new example is saved."
                        )

                print("\nTraining:", word)
                print("Press R to record an example.")
                print("Press N for next word.")
                print("Press Q to quit training.")

                recording = False
                sequence = []
                examples = 0
                replacement_applied = False

                while True:

                    success, frame = cap.read()

                    if not success:
                        break

                    frame = cv2.flip(frame, 1)
                    frame = cv2.resize(
                        frame,
                        (CAM_WIDTH, CAM_HEIGHT)
                    )

                    rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    results = hands.process(rgb)
                    features = None

                    if results.multi_hand_landmarks:

                        hand = results.multi_hand_landmarks[0]

                        mp_draw.draw_landmarks(
                            frame,
                            hand,
                            mp_hands.HAND_CONNECTIONS
                        )

                        features = extract_features(hand)

                    if recording:

                        if features is not None:
                            sequence.append(features)

                        draw_text(
                            frame,
                            f"RECORDING {word}: "
                            f"{len(sequence)}/{SEQUENCE_LENGTH}",
                            (0, 255, 255)
                        )

                        if len(sequence) >= SEQUENCE_LENGTH:

                            sample = np.array(
                                sequence[:SEQUENCE_LENGTH],
                                dtype=np.float32
                            )

                            # Remove old recordings only once,
                            # when the first new example is ready.
                            if (
                                replace_existing
                                and not replacement_applied
                            ):
                                mask = y != word
                                X = X[mask]
                                y = y[mask]
                                replacement_applied = True

                            X = np.concatenate(
                                [X, sample[np.newaxis, :, :]],
                                axis=0
                            )

                            y = np.concatenate(
                                [y, np.array([word])]
                            )

                            save_data(X, y)

                            examples += 1
                            recording = False
                            sequence = []

                            print(
                                f"Saved {word} - "
                                f"Example {examples}"
                            )

                    else:

                        draw_text(
                            frame,
                            f"WORD: {word} | R: Record | N: Next | Q: Quit"
                        )

                    cv2.imshow(
                        "SIGN CIPHER - WORD TRAINING",
                        frame
                    )

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q"):
                        raise KeyboardInterrupt

                    elif key == ord("n"):
                        break

                    elif key == ord("r") and not recording:

                        recording = True
                        sequence = []


                        print(
                            f"Recording {word}. "
                            "Perform the correct sign now."
                        )

    except KeyboardInterrupt:
        print("\nTraining stopped.")

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nTraining data saved:", DATA_FILE)
    print("Total examples:", len(X)) 


# ==========================================
# WORD CLASSIFIER
# ==========================================

def predict_word(sequence, X, y):

    if len(X) == 0:
        return "NO TRAINING DATA", 0.0

    query = np.asarray(
        sequence,
        dtype=np.float32
    )

    # Compare the live sequence with saved examples
    distances = np.sqrt(
        np.mean((X - query[np.newaxis, :, :]) ** 2, axis=(1, 2))
    )

    nearest = np.argsort(distances)[:min(5, len(distances))]

    labels = y[nearest]

    values, counts = np.unique(
        labels,
        return_counts=True
    )

    best = values[np.argmax(counts)]

    best_distance = float(
        np.min(distances[nearest])
    )

    if best_distance > DISTANCE_THRESHOLD:
        return "UNCERTAIN", best_distance

    return str(best), best_distance


# ==========================================
# LIVE WORD RECOGNITION
# ==========================================

def recognize_word_signs():

    X, y = load_data()

    if len(X) == 0:
        print("No word signs trained yet.")
        print("Use Word Training first.")
        return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Webcam unavailable.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    sequence = deque(maxlen=SEQUENCE_LENGTH)

    last_prediction = ""
    last_print_time = 0

    print("\n================================")
    print(" SIGNBRIDGE AI LIVE WORD MODE")
    print("================================")
    print("Show a previously trained sign.")
    print("Press Q to quit.")
    print("================================\n")

    try:

        with mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        ) as hands:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)
                frame = cv2.resize(
                    frame,
                    (CAM_WIDTH, CAM_HEIGHT)
                )

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                results = hands.process(rgb)

                if results.multi_hand_landmarks:

                    hand = results.multi_hand_landmarks[0]

                    mp_draw.draw_landmarks(
                        frame,
                        hand,
                        mp_hands.HAND_CONNECTIONS
                    )

                    features = extract_features(hand)

                    sequence.append(features)

                else:

                    sequence.clear()

                if len(sequence) == SEQUENCE_LENGTH:

                    prediction, distance_value = predict_word(
                        np.array(sequence),
                        X,
                        y
                    )

                    display = prediction

                    if prediction != "UNCERTAIN":

                        now = time.time()

                        if (
                            prediction != last_prediction
                            or now - last_print_time > 2
                        ):

                            print(
                                "Recognised:",
                                prediction
                            )

                            last_prediction = prediction
                            last_print_time = now

                    draw_text(
                        frame,
                        f"WORD: {display}",
                        (0, 255, 0)
                        if prediction != "UNCERTAIN"
                        else (0, 0, 255)
                    )

                else:

                    draw_text(
                        frame,
                        f"Collecting frames: {len(sequence)}/{SEQUENCE_LENGTH}"
                    )

                cv2.imshow(
                    "SIGNBRIDGE AI - LIVE WORD RECOGNITION",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27:
                    break

    finally:

        cap.release()
        cv2.destroyAllWindows()

    print("Word recognition stopped.")


# ==========================================
# STANDALONE MENU
# ==========================================

def main():

    while True:

        print("\n================================")
        print(" SIGNBRIDGE AI - WORD MODULE")
        print("================================")
        print("1. Train Word Signs")
        print("2. Live Word Recognition")
        print("3. Exit")

        choice = input("Choose: ").strip()

        if choice == "1":
            train_word_signs()

        elif choice == "2":
            recognize_word_signs()

        elif choice == "3":
            break

        else:
            print("Invalid option.")


if __name__ == "__main__":
    main()
