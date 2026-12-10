import numpy as np

FEATURES_PER_HAND = 63
TOTAL_FEATURES = 126


def normalize_hand(hand):
    points = np.array(
        [[p.x, p.y, p.z] for p in hand.landmark],
        dtype=np.float32
    )

    points -= points[0]

    scale = np.max(np.abs(points[:, :2]))

    if scale > 0:
        points /= scale

    return points.flatten()


def extract_two_hand_features(results):
    left_hand = np.zeros(63, dtype=np.float32)
    right_hand = np.zeros(63, dtype=np.float32)

    if results.multi_hand_landmarks:
        for hand, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):
            label = handedness.classification[0].label.lower()
            features = normalize_hand(hand)

            if label == "left":
                left_hand = features
            elif label == "right":
                right_hand = features

    return np.concatenate(
        [left_hand, right_hand]
    ).astype(np.float32)


def validate_features(features):
    if features.shape != (126,):
        raise ValueError(
            f"Expected 126 features, got {features.shape}"
        )
    return True
