
import os
import cv2
import numpy as np
import mediapipe as mp

from two_hand_features import extract_two_hand_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "two_hand_word_samples.npz")

FRAMES_PER_SAMPLE = 30
SAMPLES_PER_WORD = 10

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def save_dataset(new_X, new_y):
    new_X = np.array(new_X, dtype=np.float32)
    new_y = np.array(new_y)

    if os.path.exists(DATA_FILE):
        old = np.load(DATA_FILE, allow_pickle=True)
        X = np.concatenate([old["X"], new_X], axis=0)
        y = np.concatenate([old["y"], new_y], axis=0)
    else:
        X, y = new_X, new_y

    np.savez_compressed(DATA_FILE, X=X, y=y)

    print("\nDataset saved successfully!")
    print("Total sequences:", len(X))
    print("Dataset shape:", X.shape)
    print("File:", DATA_FILE)


def main():
    print("\n===== SIGN CIPHER: TWO-HAND WORD TRAINING =====")
    print("Enter words separated by commas.")
    print("Example: HELLO, THANK YOU, SORRY, YES, NO")

    words_input = input("\nWords to train: ").strip()

    words = [
        word.strip().upper()
        for word in words_input.split(",")
        if word.strip()
    ]

    if not words:
        print("No words entered.")
        return

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("Could not open camera.")
        return

    all_X = []
    all_y = []

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        ) as hands:

            for word in words:
                print(f"\n===== TRAINING: {word} =====")

                sample_number = 0

                while sample_number < SAMPLES_PER_WORD:
                    sequence = []
                    recording = False

                    print(
                        f"\n{word}: Sample "
                        f"{sample_number + 1}/{SAMPLES_PER_WORD}"
                    )
                    print("Show both hands, then press SPACE to record.")
                    print("Press Q to quit.")

                    while True:
                        ret, frame = cap.read()

                        if not ret:
                            continue

                        frame = cv2.flip(frame, 1)
                        rgb = cv2.cvtColor(
                            frame, cv2.COLOR_BGR2RGB
                        )

                        results = hands.process(rgb)

                        hand_count = (
                            len(results.multi_hand_landmarks)
                            if results.multi_hand_landmarks else 0
                        )

                        if results.multi_hand_landmarks:
                            for hand in results.multi_hand_landmarks:
                                mp_draw.draw_landmarks(
                                    frame,
                                    hand,
                                    mp_hands.HAND_CONNECTIONS
                                )

                        if not recording:
                            status = (
                                "BOTH HANDS DETECTED - PRESS SPACE"
                                if hand_count == 2
                                else "SHOW BOTH HANDS"
                            )
                        else:
                            status = (
                                f"RECORDING: {len(sequence)}"
                                f"/{FRAMES_PER_SAMPLE}"
                            )

                        cv2.putText(
                            frame, word,
                            (30, 45),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (0, 255, 0), 3
                        )

                        cv2.putText(
                            frame, status,
                            (30, 90),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 2
                        )

                        cv2.imshow(
                            "SIGN CIPHER - TWO HAND WORD TRAINING",
                            frame
                        )

                        key = cv2.waitKey(1) & 0xFF

                        if key == ord("q"):
                            raise KeyboardInterrupt

                        if key == 32 and not recording:
                            if hand_count == 2:
                                recording = True
                                sequence = []
                                print("Recording started!")
                            else:
                                print("Please show both hands first.")

                        if recording:
                            if hand_count == 2:
                                features = extract_two_hand_features(
                                    results
                                )
                                sequence.append(features)

                                if len(sequence) >= FRAMES_PER_SAMPLE:
                                    all_X.append(
                                        np.array(
                                            sequence,
                                            dtype=np.float32
                                        )
                                    )
                                    all_y.append(word)

                                    sample_number += 1
                                    print(
                                        f"Saved {word} sample "
                                        f"{sample_number}/"
                                        f"{SAMPLES_PER_WORD}"
                                    )
                                    break
                            else:
                                print(
                                    "Both hands lost. "
                                    "Restart this sample."
                                )
                                sequence = []
                                recording = False

            save_dataset(all_X, all_y)

    except KeyboardInterrupt:
        print("\nTraining stopped by user.")

        if all_X:
            save_dataset(all_X, all_y)

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
