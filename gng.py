
import cv2
import mediapipe as mp
import numpy as np
import os
import time
import string
import sounddevice as sd
import speech_recognition as sr

# ==========================================
# SIGNBRIDGE AI
# ISL Fingerspelling Translator
# ==========================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(PROJECT_DIR, "isl_samples.npz")
IMAGE_DIR = os.path.join(PROJECT_DIR, "sign_images")

os.makedirs(IMAGE_DIR, exist_ok=True)

LETTERS = list(string.ascii_uppercase)
SAMPLES_PER_LETTER = 30

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.65,
    min_tracking_confidence=0.65
)


# ==========================================
# HAND LANDMARK EXTRACTION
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


def load_data():
    if not os.path.exists(DATA_FILE):
        return np.empty((0, 63)), np.empty((0,), dtype=str)

    data = np.load(DATA_FILE, allow_pickle=True)

    return data["X"], data["y"]


def save_data(X, y):
    np.savez(DATA_FILE, X=X, y=y)


# ==========================================
# TRAINING MODE
# ==========================================

def training_mode():

    X, y = load_data()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot access webcam!")
        return

    selected_letter = None
    collecting = False
    collected = 0
    samples = []
    last_crop = None

    print("\nSIGNBRIDGE AI TRAINING MODE")
    print("Press A-Z to train a letter.")
    print("Hold the same hand sign while collecting.")
    print("Press ESC to exit.\n")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:

            hand = results.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame, hand, mp_hands.HAND_CONNECTIONS
            )

            features = get_features(hand)

            # Save a representative hand image
            h, w, _ = frame.shape

            xs = [int(p.x * w) for p in hand.landmark]
            ys = [int(p.y * h) for p in hand.landmark]

            x1 = max(0, min(xs) - 50)
            y1 = max(0, min(ys) - 50)
            x2 = min(w, max(xs) + 50)
            y2 = min(h, max(ys) + 50)

            if x2 > x1 and y2 > y1:
                last_crop = frame[y1:y2, x1:x2].copy()

            if collecting:
                samples.append(features)
                collected += 1

                if collected >= SAMPLES_PER_LETTER:

                    X = np.vstack([X, np.array(samples)])
                    y = np.concatenate([
                        y,
                        np.array(
                            [selected_letter] * len(samples)
                        )
                    ])

                    save_data(X, y)

                    if last_crop is not None:
                        image_path = os.path.join(
                            IMAGE_DIR,
                            selected_letter + ".jpg"
                        )
                        cv2.imwrite(image_path, last_crop)

                    print(
                        f"Successfully trained {selected_letter} "
                        f"with {len(samples)} samples!"
                    )

                    collecting = False
                    selected_letter = None
                    samples = []
                    collected = 0

        cv2.putText(
            frame,
            "TRAINING MODE - Press A-Z",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        if collecting:
            cv2.putText(
                frame,
                f"Training {selected_letter}: {collected}/{SAMPLES_PER_LETTER}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        cv2.imshow("SIGNBRIDGE AI - TRAINING", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            break

        if not collecting and ord('a') <= key <= ord('z'):
            selected_letter = chr(key).upper()
            collecting = True
            collected = 0
            samples = []

            print(f"Collecting samples for {selected_letter}...")

    cap.release()
    cv2.destroyAllWindows()


# ==========================================
# RECOGNITION ENGINE
# ==========================================

def predict_letter(features, X, y):

    if len(X) == 0:
        return "NO DATA", 0

    distances = np.linalg.norm(X - features, axis=1)

    k = min(5, len(distances))

    nearest = np.argsort(distances)[:k]

    labels = y[nearest]

    values, counts = np.unique(
        labels, return_counts=True
    )

    best = values[np.argmax(counts)]

    confidence = np.max(counts) / k

    # Reject uncertain predictions
    if distances[nearest[0]] > 1.5 or confidence < 0.4:
        return "UNKNOWN", confidence

    return str(best), confidence


# ==========================================
# ISL TO ENGLISH
# ==========================================

def recognition_mode():

    X, y = load_data()

    if len(X) == 0:
        print("No training data found. Train A-Z first.")
        return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot access webcam!")
        return

    sentence = ""
    prediction = "Waiting..."
    previous = None
    stable_frames = 0
    last_added = 0

    print("\nISL TO ENGLISH MODE")
    print("Hold a trained sign steadily to add a letter.")
    print("Press SPACE to add a space.")
    print("Press BACKSPACE to delete.")
    print("Press C to clear.")
    print("Press ESC to exit.\n")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        current = "UNKNOWN"

        if results.multi_hand_landmarks:

            hand = results.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame, hand, mp_hands.HAND_CONNECTIONS
            )

            features = get_features(hand)

            current, confidence = predict_letter(
                features, X, y
            )

            if current == previous and current not in (
                "UNKNOWN", "NO DATA"
            ):
                stable_frames += 1
            else:
                stable_frames = 0

            previous = current

            # Add a letter after a stable gesture
            if (
                stable_frames >= 12
                and time.time() - last_added > 1.2
            ):
                sentence += current
                last_added = time.time()
                stable_frames = 0

        else:
            previous = None
            stable_frames = 0

        cv2.putText(
            frame,
            f"Gesture: {current}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"English: {sentence[-45:]}",
            (20, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "SPACE: Space | BACKSPACE: Delete | C: Clear | ESC: Exit",
            (20, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1
        )

        cv2.imshow("SIGNBRIDGE AI - RECOGNITION", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            break

        elif key == 32:
            sentence += " "

        elif key == 8:
            sentence = sentence[:-1]

        elif key == ord('c'):
            sentence = ""

    cap.release()
    cv2.destroyAllWindows()

    print("\nRecognized text:", sentence)


# ==========================================
# ENGLISH TO ISL
# ==========================================

def display_signs(text):

    text = text.upper()

    print("\nENGLISH TO ISL")
    print("Showing the trained alphabet signs.")
    print("Press any key for the next letter.")
    print("Press ESC to stop.\n")

    for letter in text:

        if letter == " ":
            continue

        if letter not in LETTERS:
            continue

        image_path = os.path.join(
            IMAGE_DIR, letter + ".jpg"
        )

        screen = np.zeros((550, 750, 3), dtype=np.uint8)

        cv2.putText(
            screen,
            f"LETTER: {letter}",
            (30, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (0, 255, 255),
            3
        )

        if os.path.exists(image_path):

            sign_image = cv2.imread(image_path)

            if sign_image is not None:

                h, w = sign_image.shape[:2]

                max_w, max_h = 650, 400

                scale = min(max_w / w, max_h / h)

                new_size = (
                    int(w * scale),
                    int(h * scale)
                )

                sign_image = cv2.resize(
                    sign_image, new_size
                )

                x = (750 - new_size[0]) // 2
                y = 100 + (400 - new_size[1]) // 2

                screen[
                    y:y + new_size[1],
                    x:x + new_size[0]
                ] = sign_image

        else:

            cv2.putText(
                screen,
                "SIGN NOT TRAINED",
                (140, 290),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

            cv2.putText(
                screen,
                "Train this letter in Training Mode",
                (110, 350),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )

        cv2.putText(
            screen,
            "Press any key for next | ESC to exit",
            (90, 520),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1
        )

        cv2.imshow("SIGNBRIDGE AI - ENGLISH TO ISL", screen)

        key = cv2.waitKey(0) & 0xFF

        if key == 27:
            break

    cv2.destroyAllWindows()


# ==========================================
# VOICE TO ISL
# ==========================================

def voice_mode():

    print("\nVOICE TO ISL")
    print("Recording for 5 seconds...")
    print("Speak clearly.\n")

    try:

        sample_rate = 16000
        duration = 5

        audio = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="int16"
        )

        sd.wait()

        recognizer = sr.Recognizer()

        audio_data = sr.AudioData(
            audio.tobytes(),
            sample_rate,
            2
        )

        print("Converting speech to text...")

        text = recognizer.recognize_google(
            audio_data,
            language="en-IN"
        )

        print("\nYou said:", text)

        display_signs(text)

    except sr.UnknownValueError:
        print("Sorry, I could not understand your speech.")

    except sr.RequestError:
        print("Speech recognition requires an internet connection.")

    except Exception as error:
        print("Audio error:", error)


# ==========================================
# MAIN MENU
# ==========================================

def main():

    while True:

        print("\n")
        print("=" * 48)
        print("          SIGNBRIDGE AI")
        print("     INDIAN SIGN LANGUAGE PROJECT")
        print("=" * 48)

        print("\n1. ISL TO ENGLISH - Webcam Recognition")
        print("2. TRAIN SIGN LANGUAGE - A to Z")
        print("3. ENGLISH TO ISL - Type Text")
        print("4. VOICE TO ISL - Speak")
        print("5. EXIT")

        choice = input("\nEnter your choice (1-5): ").strip()

        if choice == "1":
            recognition_mode()

        elif choice == "2":
            training_mode()

        elif choice == "3":
            text = input("Enter your English text: ")
            display_signs(text)

        elif choice == "4":
            voice_mode()

        elif choice == "5":
            print("\nThank you for using SIGNBRIDGE AI!")
            break

        else:
            print("\nInvalid choice. Please select 1-5.")


if __name__ == "__main__":
    main()
