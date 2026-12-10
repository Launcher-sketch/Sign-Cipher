
"""
=========================================================
                 SIGN CIPHER 2.0
       Improved Hand Detection and Recognition
=========================================================

EXISTING DATASETS:
1. isl_samples.npz
   Main A-Z alphabet, 63 features.

2. isl_samples_v2.npz
   Two-hand-format alphabet, 126 features.

3. word_sign_samples_labeled.npz
   Single-hand word sequences, 30 x 63.

4. two_hand_word_samples.npz
   Optional two-hand word sequences, 30 x 126.

All existing datasets are READ-ONLY.

CONTROLS:
1 = Main alphabet
2 = Two-hand alphabet
3 = Single-hand words
4 = Two-hand words (if dataset exists)

SPACE = Add space
BACKSPACE = Delete
C = Clear
S = Save
Q = Quit
"""

import os
import cv2
import time
import numpy as np
import mediapipe as mp

from collections import deque
from two_hand_features import extract_two_hand_features


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ALPHABET_DATA = os.path.join(
    BASE_DIR, "isl_samples.npz"
)

TWO_HAND_DATA = os.path.join(
    BASE_DIR, "isl_samples_v2.npz"
)

WORD_DATA = os.path.join(
    BASE_DIR, "word_sign_samples_labeled.npz"
)

TWO_HAND_WORD_DATA = os.path.join(
    BASE_DIR, "two_hand_word_samples.npz"
)

SENTENCE_FILE = os.path.join(
    BASE_DIR, "sign_cipher_sentence.txt"
)


# =========================================================
# SETTINGS
# =========================================================

K_NEIGHBORS = 5

DISTANCE_THRESHOLD = 1.5
CONFIDENCE_THRESHOLD = 0.4

STABLE_FRAMES = 12

WORD_SEQUENCE_LENGTH = 30
WORD_DISTANCE_THRESHOLD = 0.45

HAND_HISTORY_SIZE = 7
HAND_VOTES_REQUIRED = 5

PREDICTION_HISTORY_SIZE = 7
PREDICTION_VOTES_REQUIRED = 5


# =========================================================
# ORIGINAL ONE-HAND FEATURE EXTRACTION
# =========================================================

def get_features(hand):

    points = np.array(
        [[p.x, p.y, p.z] for p in hand.landmark],
        dtype=np.float32
    )

    points -= points[0]

    scale = np.max(np.abs(points[:, :2]))

    if scale > 0:
        points /= scale

    return points.flatten()


# =========================================================
# LOAD NORMAL DATASETS
# =========================================================

def load_xy(path, expected_features):

    if not os.path.exists(path):

        print("[INFO] Dataset unavailable:", os.path.basename(path))

        return None, None

    try:

        with np.load(path, allow_pickle=True) as data:

            X = data["X"].astype(np.float32)
            y = data["y"]

    except Exception as error:

        print("[ERROR] Dataset loading failed:", error)

        return None, None

    if X.ndim != 2 or X.shape[1] != expected_features:

        print("[ERROR] Incorrect dataset shape:", X.shape)

        return None, None

    if len(X) == 0 or len(y) != len(X):

        print("[ERROR] Empty or invalid dataset.")

        return None, None

    return X, y


# =========================================================
# LOAD SEQUENCE DATASETS
# =========================================================

def load_sequences(path, expected_features):

    if not os.path.exists(path):

        print("[INFO] Sequence dataset unavailable:", os.path.basename(path))

        return None, None

    try:

        with np.load(path, allow_pickle=True) as data:

            X = data["X"].astype(np.float32)
            y = data["y"]

    except Exception as error:

        print("[ERROR] Sequence loading failed:", error)

        return None, None

    expected_shape = (
        WORD_SEQUENCE_LENGTH,
        expected_features
    )

    if X.ndim != 3 or tuple(X.shape[1:]) != expected_shape:

        print("[ERROR] Incorrect sequence shape:", X.shape)

        return None, None

    if len(X) == 0 or len(y) != len(X):

        print("[ERROR] Invalid sequence dataset.")

        return None, None

    return X, y


# =========================================================
# KNN LETTER PREDICTION
# =========================================================

def predict_letter(features, X, y):

    if X is None or len(X) == 0:

        return "NO DATA", 0.0

    distances = np.linalg.norm(
        X - features,
        axis=1
    )

    k = min(K_NEIGHBORS, len(distances))

    nearest = np.argsort(distances)[:k]

    labels = y[nearest]

    values, counts = np.unique(
        labels,
        return_counts=True
    )

    best = values[np.argmax(counts)]

    confidence = float(np.max(counts) / k)

    best_distance = float(distances[nearest[0]])

    if (
        best_distance > DISTANCE_THRESHOLD
        or confidence < CONFIDENCE_THRESHOLD
    ):

        return "UNKNOWN", confidence

    return str(best), confidence


# =========================================================
# WORD PREDICTION
# =========================================================

def predict_word(sequence, X, y):

    if X is None or len(X) == 0:

        return "NO DATA", 0.0

    differences = X - sequence[np.newaxis, :, :]

    distances = np.sqrt(
        np.mean(differences ** 2, axis=(1, 2))
    )

    k = min(K_NEIGHBORS, len(distances))

    nearest = np.argsort(distances)[:k]

    labels = y[nearest]

    values, counts = np.unique(
        labels,
        return_counts=True
    )

    best = str(values[np.argmax(counts)])

    confidence = float(np.max(counts) / k)

    if distances[nearest[0]] > WORD_DISTANCE_THRESHOLD:

        return "UNCERTAIN", confidence

    return best, confidence


# =========================================================
# STABILIZE HAND COUNT
# =========================================================

def get_stable_hand_count(history):

    if len(history) < HAND_HISTORY_SIZE:

        return None

    counts = list(history)

    for expected in (2, 1, 0):

        if counts.count(expected) >= HAND_VOTES_REQUIRED:

            return expected

    return None


# =========================================================
# STABILIZE PREDICTIONS
# =========================================================

def get_stable_prediction(history):

    if len(history) < PREDICTION_HISTORY_SIZE:

        return None

    values, counts = np.unique(
        list(history),
        return_counts=True
    )

    best_index = np.argmax(counts)

    best = str(values[best_index])

    votes = int(counts[best_index])

    if votes >= PREDICTION_VOTES_REQUIRED:

        return best

    return None


# =========================================================
# SAVE SENTENCE
# =========================================================

def save_sentence(sentence):

    try:

        with open(
            SENTENCE_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(sentence)

        print("[SAVED]", SENTENCE_FILE)

    except Exception as error:

        print("[ERROR] Could not save:", error)


# =========================================================
# DRAW INTERFACE
# =========================================================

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


# =========================================================
# MAIN PROGRAM
# =========================================================

def main():

    print("\n======================================")
    print("          SIGN CIPHER 2.0")
    print("======================================")

    print("\nLoading trained datasets...")

    alphabet_X, alphabet_y = load_xy(
        ALPHABET_DATA, 63
    )

    two_hand_X, two_hand_y = load_xy(
        TWO_HAND_DATA, 126
    )

    word_X, word_y = load_sequences(
        WORD_DATA, 63
    )

    two_word_X, two_word_y = load_sequences(
        TWO_HAND_WORD_DATA, 126
    )

    print("\nDATASET STATUS")

    if alphabet_X is not None:
        print("A-Z alphabet:", len(alphabet_X))

    if two_hand_X is not None:
        print("Two-hand alphabet:", len(two_hand_X))

    if word_X is not None:
        print("Single-hand words:", len(word_X))

    if two_word_X is not None:
        print("Two-hand words:", len(two_word_X))

    if all(
        dataset is None
        for dataset in (
            alphabet_X,
            two_hand_X,
            word_X,
            two_word_X
        )
    ):

        print("No usable datasets found.")

        return

    # =====================================================
    # CAMERA
    # =====================================================

    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():

        print("Cannot access webcam!")

        return

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    # =====================================================
    # VARIABLES
    # =====================================================

    sentence = ""

    mode = 1

    current_prediction = "SHOW A SIGN"

    confidence = 0.0

    # Alphabet smoothing
    stable_label = None
    stable_frames = 0
    sign_latched = False

    # Two-hand stabilization
    hand_count_history = deque(
        maxlen=HAND_HISTORY_SIZE
    )

    prediction_history = deque(
        maxlen=PREDICTION_HISTORY_SIZE
    )

    last_two_hand_letter = None

    # Word recognition
    word_sequence = []

    word_latched = False

    word_empty_frames = 0

    mode_names = {
        1: "MAIN ALPHABET A-Z",
        2: "STABILIZED TWO-HAND ALPHABET",
        3: "SINGLE-HAND WORDS",
        4: "TWO-HAND WORDS"
    }

    print("\nCONTROLS")
    print("--------------------------------------")
    print("1 = Main alphabet")
    print("2 = Two-hand alphabet")
    print("3 = Single-hand words")
    print("4 = Two-hand words")
    print("SPACE = Space")
    print("BACKSPACE = Delete")
    print("C = Clear")
    print("S = Save")
    print("Q = Quit")

    try:

        with mp_hands.Hands(

            static_image_mode=False,

            max_num_hands=2,

            model_complexity=1,

            min_detection_confidence=0.55,

            min_tracking_confidence=0.55

        ) as hands:

            while True:

                success, frame = cap.read()

                if not success:

                    print("Camera frame unavailable.")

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

                hand_count_history.append(hand_count)

                # Draw all detected hands
                for hand in detected_hands:

                    mp_draw.draw_landmarks(
                        frame,
                        hand,
                        mp_hands.HAND_CONNECTIONS
                    )

                current_prediction = "WAITING"

                confidence = 0.0

                # =================================================
                # MODE 1 - ORIGINAL A-Z
                # =================================================

                if mode == 1:

                    prediction_history.clear()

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
                                    "[LETTER]",
                                    prediction
                                )

                    else:

                        stable_label = None

                        stable_frames = 0

                        sign_latched = False

                        if hand_count > 1:

                            current_prediction = "SHOW ONE HAND"

                        elif alphabet_X is None:

                            current_prediction = "DATA UNAVAILABLE"

                # =================================================
                # MODE 2 - IMPROVED TWO-HAND ALPHABET
                # =================================================

                elif mode == 2:

                    stable_hand_count = get_stable_hand_count(
                        hand_count_history
                    )

                    # Do not classify until detection is stable.
                    if stable_hand_count is None:

                        current_prediction = "STABILIZING HAND DETECTION"

                    # Require both hands to be visible.
                    elif stable_hand_count == 2:

                        if hand_count != 2:

                            current_prediction = "HOLD BOTH HANDS STEADY"

                        elif two_hand_X is None:

                            current_prediction = "DATA UNAVAILABLE"

                        else:

                            # Extract only complete two-hand frames.
                            features = extract_two_hand_features(
                                results
                            )

                            prediction, confidence = predict_letter(
                                features,
                                two_hand_X,
                                two_hand_y
                            )

                            current_prediction = prediction

                            prediction_history.append(
                                prediction
                            )

                            stable_prediction = get_stable_prediction(
                                prediction_history
                            )

                            if stable_prediction == "UNKNOWN":

                                last_two_hand_letter = None

                            elif (
                                stable_prediction is not None
                                and stable_prediction != "NO DATA"
                                and stable_prediction != last_two_hand_letter
                            ):

                                sentence += stable_prediction

                                last_two_hand_letter = stable_prediction

                                print(
                                    "[TWO-HAND LETTER]",
                                    stable_prediction
                                )

                    # A stable one-hand result means
                    # the user needs to show both hands.
                    elif stable_hand_count == 1:

                        current_prediction = "SHOW BOTH HANDS"

                        prediction_history.clear()

                        last_two_hand_letter = None

                    # Reset only after a stable no-hand result.
                    elif stable_hand_count == 0:

                        current_prediction = "SHOW BOTH HANDS"

                        prediction_history.clear()

                        last_two_hand_letter = None

                # =================================================
                # MODE 3 - SINGLE-HAND WORDS
                # =================================================

                elif mode == 3:

                    prediction_history.clear()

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
                                "NO DATA"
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
                                    "[WORD]",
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

                # =================================================
                # MODE 4 - TWO-HAND WORDS
                # =================================================

                elif mode == 4:

                    stable_hand_count = get_stable_hand_count(
                        hand_count_history
                    )

                    if two_word_X is None:

                        current_prediction = "TRAIN TWO-HAND WORDS FIRST"

                        word_sequence.clear()

                    elif stable_hand_count is None:

                        current_prediction = "STABILIZING HAND DETECTION"

                    elif stable_hand_count != 2:

                        current_prediction = "SHOW BOTH HANDS"

                        word_sequence.clear()

                        word_latched = False

                    elif hand_count == 2:

                        features = extract_two_hand_features(
                            results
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
                                two_word_X,
                                two_word_y
                            )

                            current_prediction = prediction

                            if prediction in (
                                "UNCERTAIN",
                                "NO DATA"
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
                                    "[TWO-HAND WORD]",
                                    prediction
                                )

                # =================================================
                # DISPLAY INTERFACE
                # =================================================

                cv2.rectangle(
                    frame,
                    (0, 0),
                    (frame.shape[1], 205),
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
                    (15, 65),
                    0.55
                )

                draw_text(
                    frame,
                    "GESTURE: " + current_prediction,
                    (15, 105),
                    0.65,
                    (0, 255, 0)
                )

                draw_text(
                    frame,
                    "CONFIDENCE: " + str(round(confidence, 2)),
                    (15, 140),
                    0.5
                )

                draw_text(
                    frame,
                    "SENTENCE: " + sentence[-60:],
                    (15, 175),
                    0.55,
                    (0, 255, 255)
                )

                draw_text(
                    frame,
                    "HANDS: " + str(hand_count) + "/2",
                    (15, 200),
                    0.45
                )

                draw_text(
                    frame,
                    "SPACE: SPACE | BACKSPACE: DELETE | C: CLEAR | S: SAVE | Q: QUIT",
                    (10, frame.shape[0] - 15),
                    0.42
                )

                cv2.imshow(
                    "SIGN CIPHER 2.0 - IMPROVED",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                # =================================================
                # KEYBOARD CONTROLS
                # =================================================

                if key in (ord("q"), 27):

                    break

                elif key in (
                    ord("1"),
                    ord("2"),
                    ord("3"),
                    ord("4")
                ):

                    mode = int(chr(key))

                    stable_label = None

                    stable_frames = 0

                    sign_latched = False

                    word_sequence.clear()

                    word_latched = False

                    word_empty_frames = 0

                    hand_count_history.clear()

                    prediction_history.clear()

                    last_two_hand_letter = None

                    print(
                        "\nSwitched to:",
                        mode_names[mode]
                    )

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

    except Exception as error:

        print("\nPROGRAM ERROR:", error)

        raise

    finally:

        cap.release()

        cv2.destroyAllWindows()

    print("\n======================================")
    print("FINAL SENTENCE:")
    print(sentence)
    print("======================================")


# =========================================================
# START
# =========================================================

if __name__ == "__main__":

    main()
