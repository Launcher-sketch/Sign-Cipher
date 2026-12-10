
"""
SIGN CIPHER 2.0
Independent sign-language recognition and sentence builder.

Existing datasets are reused without modification:
1. isl_samples.npz          - 26-letter alphabet (63 features)
2. isl_samples_v2.npz       - Two-hand dataset (126 features)
3. word_sign_samples.npz    - Word sequences (30 x 63 features)

Controls:
1 = Main alphabet A-Z
2 = Two-hand alphabet
3 = Word recognition
SPACE = Add space
BACKSPACE = Delete
C = Clear sentence
S = Save sentence
Q / ESC = Quit
"""

import os
import cv2
import time
import mediapipe as mp
import numpy as np

from two_hand_features import extract_two_hand_features


# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ALPHABET_DATA = os.path.join(BASE_DIR, "isl_samples.npz")
TWO_HAND_DATA = os.path.join(BASE_DIR, "isl_samples_v2.npz")
WORD_DATA = os.path.join(BASE_DIR, "word_sign_samples_labeled.npz")

SENTENCE_FILE = os.path.join(
    BASE_DIR, "sign_cipher_sentence.txt"
)


# ==========================================
# SETTINGS
# ==========================================

K_NEIGHBORS = 5

DISTANCE_THRESHOLD = 1.5
CONFIDENCE_THRESHOLD = 0.4

STABLE_FRAMES = 12

WORD_SEQUENCE_LENGTH = 30
WORD_DISTANCE_THRESHOLD = 0.45


# ==========================================
# ORIGINAL 26-LETTER FEATURE EXTRACTION
# ==========================================

def get_features(hand):

    points = np.array(
        [[p.x, p.y, p.z] for p in hand.landmark],
        dtype=np.float32
    )

    # Move wrist to origin
    points -= points[0]

    # Normalize scale
    scale = np.max(np.abs(points[:, :2]))

    if scale > 0:
        points /= scale

    return points.flatten()


# ==========================================
# LOAD ALPHABET DATASETS
# ==========================================

def load_xy(path, expected_features):

    if not os.path.exists(path):
        print("Dataset not found:", path)
        return None, None

    try:
        data = np.load(path, allow_pickle=True)

        X = data["X"].astype(np.float32)
        y = data["y"]

        data.close()

    except Exception as error:
        print("Dataset loading error:", error)
        return None, None

    if X.ndim != 2 or X.shape[1] != expected_features:
        print("Invalid dataset shape:", X.shape)
        return None, None

    if len(X) == 0 or len(y) != len(X):
        print("Dataset is empty or invalid.")
        return None, None

    return X, y


# ==========================================
# LOAD WORD DATASET
# ==========================================

def load_word_data():

    if not os.path.exists(WORD_DATA):
        print("Word dataset not found.")
        return None, None

    try:
        data = np.load(WORD_DATA, allow_pickle=True)

        X = data["X"].astype(np.float32)
        y = data["y"]

        data.close()

    except Exception as error:
        print("Word dataset error:", error)
        return None, None

    if (
        X.ndim != 3
        or X.shape[1:] != (WORD_SEQUENCE_LENGTH, 63)
    ):
        print("Invalid word dataset shape:", X.shape)
        return None, None

    if len(X) == 0 or len(y) != len(X):
        print("Word dataset is empty or invalid.")
        return None, None

    return X, y


# ==========================================
# MAIN ALPHABET PREDICTION
# Same logic as original gng.py
# ==========================================

def predict_letter(features, X, y):

    if X is None or len(X) == 0:
        return "NO DATA", 0

    distances = np.linalg.norm(X - features, axis=1)

    k = min(K_NEIGHBORS, len(distances))

    nearest = np.argsort(distances)[:k]

    labels = y[nearest]

    values, counts = np.unique(
        labels, return_counts=True
    )

    best = values[np.argmax(counts)]

    confidence = np.max(counts) / k

    if (
        distances[nearest[0]] > DISTANCE_THRESHOLD
        or confidence < CONFIDENCE_THRESHOLD
    ):
        return "UNKNOWN", confidence

    return str(best), confidence


# ==========================================
# WORD PREDICTION
# ==========================================

def predict_word(sequence, X, y):

    if X is None or len(X) == 0:
        return "NO WORD DATA", 0

    differences = X - sequence[np.newaxis, :, :]

    distances = np.sqrt(
        np.mean(differences ** 2, axis=(1, 2))
    )

    k = min(K_NEIGHBORS, len(distances))

    nearest = np.argsort(distances)[:k]

    labels = y[nearest]

    values, counts = np.unique(
        labels, return_counts=True
    )

    best = str(values[np.argmax(counts)])

    confidence = np.max(counts) / k

    if distances[nearest[0]] > WORD_DISTANCE_THRESHOLD:
        return "UNCERTAIN", confidence

    return best, confidence


# ==========================================
# SAVE SENTENCE
# ==========================================

def save_sentence(sentence):

    try:
        with open(
            SENTENCE_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(sentence)

        print("Sentence saved:", SENTENCE_FILE)

    except Exception as error:
        print("Could not save sentence:", error)


# ==========================================
# DISPLAY TEXT
# ==========================================

def draw_text(
    frame,
    text,
    position,
    scale=0.65,
    color=(255, 255, 255)
):

    cv2.putText(
        frame,
        str(text),
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA
    )


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("\n================================")
    print("       SIGN CIPHER 2.0")
    print("================================")

    print("\nLoading previously trained data...")

    alphabet_X, alphabet_y = load_xy(
        ALPHABET_DATA, 63
    )

    two_hand_X, two_hand_y = load_xy(
        TWO_HAND_DATA, 126
    )

    word_X, word_y = load_word_data()

    if alphabet_X is not None:
        print(
            "Main alphabet loaded:",
            len(alphabet_X),
            "samples"
        )

    if two_hand_X is not None:
        print(
            "Two-hand alphabet loaded:",
            len(two_hand_X),
            "samples"
        )

    if word_X is not None:
        print(
            "Word dataset loaded:",
            len(word_X),
            "sequences"
        )

    if (
        alphabet_X is None
        and two_hand_X is None
        and word_X is None
    ):
        print("No usable datasets found.")
        return

    # ======================================
    # CAMERA
    # ======================================

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot access webcam!")
        return

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    # ======================================
    # SENTENCE VARIABLES
    # ======================================

    sentence = ""

    mode = 1

    current_prediction = "SHOW A SIGN"
    confidence = 0.0

    stable_label = None
    stable_frames = 0
    sign_latched = False

    word_sequence = []
    word_latched = False
    word_empty_frames = 0

    mode_names = {
        1: "MAIN ALPHABET A-Z",
        2: "TWO-HAND ALPHABET",
        3: "WORD RECOGNITION"
    }

    print("\nCONTROLS")
    print("--------------------------------")
    print("1 = Main alphabet A-Z")
    print("2 = Two-hand recognition")
    print("3 = Word recognition")
    print("SPACE = Add space")
    print("BACKSPACE = Delete")
    print("C = Clear sentence")
    print("S = Save sentence")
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

                detected_hands = (
                    results.multi_hand_landmarks or []
                )

                hand_count = len(detected_hands)

                # Draw landmarks
                for hand in detected_hands:

                    mp_draw.draw_landmarks(
                        frame,
                        hand,
                        mp_hands.HAND_CONNECTIONS
                    )

                current_prediction = "WAITING..."
                confidence = 0.0

                # ==================================
                # MODE 1: MAIN 26-LETTER ALPHABET
                # ==================================

                if mode == 1:

                    word_sequence.clear()
                    word_latched = False

                    if (
                        hand_count == 1
                        and alphabet_X is not None
                    ):

                        features = get_features(
                            detected_hands[0]
                        )

                        prediction, confidence = predict_letter(
                            features,
                            alphabet_X,
                            alphabet_y
                        )

                        current_prediction = prediction

                        if prediction == "UNKNOWN":

                            stable_label = None
                            stable_frames = 0
                            sign_latched = False

                        else:

                            if prediction == stable_label:
                                stable_frames += 1

                            else:
                                stable_label = prediction
                                stable_frames = 1
                                sign_latched = False

                            if (
                                stable_frames >= STABLE_FRAMES
                                and not sign_latched
                            ):

                                sentence += prediction

                                sign_latched = True

                                print(
                                    "Recognised letter:",
                                    prediction
                                )

                    else:

                        stable_label = None
                        stable_frames = 0
                        sign_latched = False

                        if hand_count > 1:
                            current_prediction = "SHOW ONE HAND"

                        elif alphabet_X is None:
                            current_prediction = "ALPHABET DATA UNAVAILABLE"

                # ==================================
                # MODE 2: TWO-HAND RECOGNITION
                # ==================================

                elif mode == 2:

                    word_sequence.clear()
                    word_latched = False

                    if (
                        hand_count > 0
                        and two_hand_X is not None
                    ):

                        features = extract_two_hand_features(
                            results
                        )

                        prediction, confidence = predict_letter(
                            features,
                            two_hand_X,
                            two_hand_y
                        )

                        current_prediction = prediction

                        if prediction == "UNKNOWN":

                            stable_label = None
                            stable_frames = 0
                            sign_latched = False

                        else:

                            if prediction == stable_label:
                                stable_frames += 1

                            else:
                                stable_label = prediction
                                stable_frames = 1
                                sign_latched = False

                            if (
                                stable_frames >= STABLE_FRAMES
                                and not sign_latched
                            ):

                                sentence += prediction

                                sign_latched = True

                                print(
                                    "Two-hand letter:",
                                    prediction
                                )

                    else:

                        stable_label = None
                        stable_frames = 0
                        sign_latched = False

                        if two_hand_X is None:
                            current_prediction = "TWO-HAND DATA UNAVAILABLE"
                        else:
                            current_prediction = "SHOW TRAINED SIGN"

                # ==================================
                # MODE 3: WORD RECOGNITION
                # ==================================

                elif mode == 3:

                    stable_label = None
                    stable_frames = 0
                    sign_latched = False

                    if (
                        hand_count == 1
                        and word_X is not None
                    ):

                        features = get_features(
                            detected_hands[0]
                        )

                        word_sequence.append(features)

                        if len(word_sequence) > WORD_SEQUENCE_LENGTH:
                            word_sequence.pop(0)

                        if len(word_sequence) == WORD_SEQUENCE_LENGTH:

                            sequence = np.asarray(
                                word_sequence,
                                dtype=np.float32
                            )

                            prediction, confidence = predict_word(
                                sequence,
                                word_X,
                                word_y
                            )

                            current_prediction = prediction

                            if prediction in (
                                "UNCERTAIN",
                                "NO WORD DATA"
                            ):

                                word_empty_frames += 1

                                if word_empty_frames >= 5:
                                    word_latched = False

                            elif not word_latched:

                                if sentence:
                                    sentence += " " + prediction
                                else:
                                    sentence = prediction

                                word_latched = True
                                word_empty_frames = 0

                                print(
                                    "Recognised word:",
                                    prediction
                                )

                    else:

                        word_sequence.clear()
                        word_empty_frames += 1

                        if word_empty_frames >= 8:
                            word_latched = False

                        if hand_count > 1:
                            current_prediction = "SHOW ONE HAND"

                        elif word_X is None:
                            current_prediction = "WORD DATA UNAVAILABLE"

                        else:
                            current_prediction = "COLLECTING WORD SIGN"

                # ==================================
                # INTERFACE
                # ==================================

                cv2.rectangle(
                    frame,
                    (0, 0),
                    (frame.shape[1], 185),
                    (25, 25, 25),
                    -1
                )

                draw_text(
                    frame,
                    "SIGN CIPHER 2.0",
                    (15, 30),
                    0.75
                )

                draw_text(
                    frame,
                    "MODE: " + mode_names[mode],
                    (15, 62),
                    0.55
                )

                draw_text(
                    frame,
                    "GESTURE: " + current_prediction,
                    (15, 98),
                    0.62,
                    (0, 255, 0)
                )

                draw_text(
                    frame,
                    "CONFIDENCE: " + str(round(confidence, 2)),
                    (15, 125),
                    0.5
                )

                draw_text(
                    frame,
                    "SENTENCE: " + sentence[-55:],
                    (15, 155),
                    0.55,
                    (0, 255, 255)
                )

                draw_text(
                    frame,
                    "HANDS: " + str(hand_count) + "/2",
                    (15, 180),
                    0.45
                )

                draw_text(
                    frame,
                    "SPACE: Space | BACKSPACE: Delete | C: Clear | S: Save | Q: Quit",
                    (10, frame.shape[0] - 15),
                    0.42
                )

                cv2.imshow(
                    "SIGN CIPHER 2.0",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                # ==================================
                # KEYBOARD CONTROLS
                # ==================================

                if key in (ord("q"), 27):
                    break

                elif key == ord("1"):

                    mode = 1

                    stable_label = None
                    stable_frames = 0
                    sign_latched = False

                    word_sequence.clear()
                    word_latched = False

                elif key == ord("2"):

                    mode = 2

                    stable_label = None
                    stable_frames = 0
                    sign_latched = False

                    word_sequence.clear()
                    word_latched = False

                elif key == ord("3"):

                    mode = 3

                    stable_label = None
                    stable_frames = 0
                    sign_latched = False

                    word_sequence.clear()
                    word_latched = False

                elif key == 32:

                    if sentence and not sentence.endswith(" "):
                        sentence += " "

                elif key in (8, 127):

                    sentence = sentence[:-1]

                elif key in (ord("c"), ord("C")):

                    sentence = ""

                    print("Sentence cleared.")

                elif key in (ord("s"), ord("S")):

                    save_sentence(sentence)

    finally:

        cap.release()
        cv2.destroyAllWindows()

    print("\nFINAL RECOGNISED SENTENCE:")
    print(sentence)

    print("\nOriginal datasets and programs remain untouched.")


# ==========================================
# START
# ==========================================

if __name__ == "__main__":
    main()
