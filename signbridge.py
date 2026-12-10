
import os
import time
from collections import deque

import cv2
import numpy as np

import gng
import word_signs


# ==========================================
# SIGN CIPHER - MAIN APPLICATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Use the labelled word dataset, preserving the original dataset.
word_signs.DATA_FILE = os.path.join(
    BASE_DIR,
    "word_sign_samples_labeled.npz"
)


def heading():
    os.system("clear")
    print("=" * 52)
    print("                  SIGN CIPHER")
    print("          AMERICAN SIGN LANGUAGE PROJECT")
    print("=" * 52)


# ==========================================
# UNIFIED PHRASE RECOGNITION
# ==========================================

def unified_phrase_recognition():

    X, y = word_signs.load_data()

    if len(X) == 0:
        print("\nNo labelled word/phrase training data found.")
        input("\nPress ENTER to continue...")
        return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("\nCannot access webcam!")
        input("\nPress ENTER to continue...")
        return

    sequence = deque(
        maxlen=word_signs.SEQUENCE_LENGTH
    )

    sentence = ""
    prediction = "WAITING..."
    had_hand = False

    print("\nSIGN CIPHER - PHRASE RECOGNITION")
    print("Show one trained word or phrase at a time.")
    print("Remove your hand between signs to add the result.")
    print("Press C to clear sentence.")
    print("Press Q or ESC to exit.\n")

    try:

        with word_signs.mp_hands.Hands(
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
                    (word_signs.CAM_WIDTH,
                     word_signs.CAM_HEIGHT)
                )

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                results = hands.process(rgb)

                if results.multi_hand_landmarks:

                    had_hand = True

                    hand = results.multi_hand_landmarks[0]

                    word_signs.mp_draw.draw_landmarks(
                        frame,
                        hand,
                        word_signs.mp_hands.HAND_CONNECTIONS
                    )

                    features = word_signs.extract_features(hand)

                    sequence.append(features)

                    if len(sequence) == word_signs.SEQUENCE_LENGTH:

                        prediction, distance = word_signs.predict_word(
                            np.array(sequence),
                            X,
                            y
                        )

                else:

                    # Commit one prediction when the hand is removed.
                    if had_hand:

                        if (
                            len(sequence) ==
                            word_signs.SEQUENCE_LENGTH
                            and prediction not in (
                                "UNCERTAIN",
                                "NO TRAINING DATA",
                                "NO DATA"
                            )
                        ):

                            sentence = (
                                sentence + " " + prediction
                            ).strip()

                            print("Recognised:", prediction)

                        sequence.clear()
                        prediction = "WAITING..."
                        had_hand = False

                # Display prediction
                cv2.rectangle(
                    frame,
                    (0, 0),
                    (word_signs.CAM_WIDTH, 120),
                    (25, 25, 25),
                    -1
                )

                cv2.putText(
                    frame,
                    "SIGN CIPHER - PHRASE MODE",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "SIGN: " + str(prediction),
                    (15, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "TEXT: " + sentence[-65:],
                    (15, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

                cv2.imshow(
                    "SIGN CIPHER - UNIFIED PHRASE RECOGNITION",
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

    input("\nPress ENTER to return to the main menu...")


# ==========================================
# MAIN MENU
# ==========================================

def main():

    while True:

        heading()

        print("\n             RECOGNITION OPTIONS")
        print("-" * 52)
        print("1. Alphabet Sign to English")
        print("2. Word Sign to English")
        print("3. Unified Sign Recognition (Phrases)")

        print("\n             TRANSLATION OPTIONS")
        print("-" * 52)
        print("4. English Text to Sign Language")
        print("5. Voice to Sign Language")

        print("\n             TRAINING OPTIONS")
        print("-" * 52)
        print("6. Train Alphabet Signs (A-Z)")
        print("7. Train Word Signs")

        print("\n8. Exit")

        print("-" * 52)

        choice = input("\nEnter your choice (1-8): ").strip()

        try:

            if choice == "1":

                gng.recognition_mode()

            elif choice == "2":

                word_signs.recognize_word_signs()

            elif choice == "3":

                unified_phrase_recognition()

            elif choice == "4":

                text = input("\nEnter your English text: ").strip()

                if text:
                    gng.display_signs(text)

            elif choice == "5":

                gng.voice_mode()

            elif choice == "6":

                gng.training_mode()

            elif choice == "7":

                word_signs.train_word_signs()

            elif choice == "8":

                print("\nThank you for using SIGN CIPHER!")
                print("Exiting application...")
                break

            else:

                print("\nInvalid choice. Select 1-8.")
                time.sleep(1)

        except KeyboardInterrupt:

            print("\n\nOperation interrupted.")

        except Exception as error:

            print("\nAn error occurred:", error)

        if choice != "8":
            input("\nPress ENTER to return to the main menu...")


if __name__ == "__main__":
    main()
