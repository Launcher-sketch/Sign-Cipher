
import os
import re
import cv2

BASE = os.path.dirname(os.path.abspath(__file__))
WORD_DIR = os.path.join(BASE, "sign_videos")
LETTER_DIR = os.path.join(BASE, "alphabet_videos")

WIDTH, HEIGHT = 960, 540
FPS = 30


def main():
    print("\nSIGNBRIDGE AI - SIGN VIDEO RECORDER")
    print("1. Record a WORD or PHRASE")
    print("2. Record an ALPHABET LETTER")

    choice = input("Choose: ").strip()

    if choice == "1":
        folder = WORD_DIR
        label = input("Enter word/phrase: ").strip().upper()
        filename = re.sub(r"\s+", "_", label)

    elif choice == "2":
        folder = LETTER_DIR
        label = input("Enter letter A-Z: ").strip().upper()

        if len(label) != 1 or not label.isalpha():
            print("Enter exactly one letter from A to Z.")
            return

        filename = label

    else:
        print("Invalid choice.")
        return

    if not filename or not re.fullmatch(r"[A-Z_]+", filename):
        print("Use English letters and spaces only.")
        return

    os.makedirs(folder, exist_ok=True)

    path = os.path.join(folder, filename + ".mp4")

    if os.path.exists(path):
        confirm = input(
            "This recording exists. Replace it? (y/n): "
        ).strip().lower()

        if confirm != "y":
            print("Cancelled.")
            return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Webcam could not be opened.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    writer = None
    recording = False

    print("\nSign:", label)
    print("Press R to START recording.")
    print("Press R again to STOP and save.")
    print("Press Q to quit.")

    try:
        while True:
            success, frame = cap.read()

            if not success:
                print("Camera frame failed.")
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (WIDTH, HEIGHT))

            if recording:
                writer.write(frame)
                message = "RECORDING - R TO STOP"
                color = (0, 0, 255)
            else:
                message = "READY - R TO START"
                color = (0, 255, 0)

            cv2.rectangle(frame, (0, 0), (WIDTH, 75), (25, 25, 25), -1)

            cv2.putText(
                frame,
                f"SIGN: {label}",
                (20, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                message,
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            cv2.imshow("SIGNBRIDGE - RECORD SIGN", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("r"):

                if not recording:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        path,
                        fourcc,
                        FPS,
                        (WIDTH, HEIGHT)
                    )

                    if not writer.isOpened():
                        print("Could not create video file.")
                        writer = None
                        break

                    recording = True
                    print("Recording started.")

                else:
                    recording = False
                    writer.release()
                    writer = None
                    print("Saved:", path)

    finally:
        if writer is not None:
            writer.release()

        cap.release()
        cv2.destroyAllWindows()

    if os.path.exists(path):
        print("\nVIDEO SAVED SUCCESSFULLY:")
        print(path)


if __name__ == "__main__":
    main()
