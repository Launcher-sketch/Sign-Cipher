
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam!")
    raise SystemExit

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    print("SIGNBRIDGE AI - TWO HAND DETECTION")
    print("Show one or both hands.")
    print("Press Q to quit.")

    while True:
        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        count = 0

        if results.multi_hand_landmarks:
            count = len(results.multi_hand_landmarks)

            for hand, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness
            ):
                mp_draw.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

                label = handedness.classification[0].label

                wrist = hand.landmark[0]

                h, w, _ = frame.shape
                x = int(wrist.x * w)
                y = int(wrist.y * h)

                cv2.putText(
                    frame,
                    label,
                    (x, y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

        cv2.putText(
            frame,
            f"HANDS DETECTED: {count}/2",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        cv2.imshow(
            "SIGNBRIDGE AI - TWO HAND DETECTION",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

