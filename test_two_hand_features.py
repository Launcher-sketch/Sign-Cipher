import cv2
import mediapipe as mp

from two_hand_features import (
    extract_two_hand_features,
    validate_features
)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise SystemExit("Webcam unavailable")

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
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, hand, mp_hands.HAND_CONNECTIONS
                )

        features = extract_two_hand_features(results)
        validate_features(features)

        count = len(results.multi_hand_landmarks or [])

        cv2.putText(
            frame, f"HANDS: {count}/2", (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )

        cv2.putText(
            frame, f"FEATURES: {len(features)}", (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2
        )

        cv2.imshow("SIGNBRIDGE AI - V2 FEATURE TEST", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

print("Two-hand feature extraction successful!")
