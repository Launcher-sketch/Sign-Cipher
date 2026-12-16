import asyncio
from pathlib import Path
import re
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
DATA_FILE = ROOT / "isl_samples.npz"
WORD_DATA_FILE = ROOT / "word_sign_samples_labeled.npz"
WORD_SEQUENCE_LENGTH = 30
WORD_FEATURES = 63

app = FastAPI(title="Sign Cipher", description="A sign-language learning and communication project.", version="0.2.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
async def warm_mediapipe_assets():
    """Prepare tracking assets before users open the camera workspace."""
    try:
        from web.vendor_mediapipe import ensure_assets
        await asyncio.to_thread(ensure_assets)
    except Exception as exc:
        # Keep the rest of the site available if an external asset host is down.
        print(f"MediaPipe startup warm-up deferred: {exc}", flush=True)


class PredictionRequest(BaseModel):
    features: list[float] = Field(min_length=126, max_length=126)


class WordPredictionRequest(BaseModel):
    sequence: list[list[float]] = Field(min_length=WORD_SEQUENCE_LENGTH, max_length=WORD_SEQUENCE_LENGTH)


@lru_cache(maxsize=1)
def load_alphabet_dataset():
    if not DATA_FILE.is_file():
        return np.empty((0, 63), dtype=np.float32), np.empty((0,), dtype=str)
    try:
        with np.load(DATA_FILE, allow_pickle=True) as data:
            X = np.asarray(data["X"], dtype=np.float32)
            y = np.asarray(data["y"]).astype(str)
        if X.ndim != 2 or X.shape[1] != 63 or len(X) != len(y):
            raise ValueError("Unexpected alphabet dataset format")
        if not np.isfinite(X).all() or any(not str(label).strip() for label in y):
            raise ValueError("Alphabet dataset contains invalid features or empty labels")
        return X, y
    except Exception as exc:
        raise RuntimeError(f"Could not load the alphabet dataset: {exc}") from exc


@lru_cache(maxsize=1)
def load_word_dataset():
    if not WORD_DATA_FILE.is_file():
        return np.empty((0, WORD_SEQUENCE_LENGTH, WORD_FEATURES), dtype=np.float32), np.empty((0,), dtype=str)
    try:
        with np.load(WORD_DATA_FILE, allow_pickle=True) as data:
            X = np.asarray(data["X"], dtype=np.float32)
            y = np.asarray(data["y"]).astype(str)
        if X.ndim != 3 or X.shape[1:] != (WORD_SEQUENCE_LENGTH, WORD_FEATURES) or len(X) != len(y):
            raise ValueError("Unexpected common-sign dataset format")
        if not np.isfinite(X).all() or any(not str(label).strip() for label in y):
            raise ValueError("Common-sign dataset contains invalid features or empty labels")
        return X, y
    except Exception as exc:
        raise RuntimeError(f"Could not load the common-sign dataset: {exc}") from exc


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/camera", include_in_schema=False)
async def camera_page():
    return FileResponse(STATIC_DIR / "camera.html")


@app.get("/common-signs", include_in_schema=False)
async def common_signs_page():
    return FileResponse(STATIC_DIR / "common-signs.html")


@app.get("/text", include_in_schema=False)
async def text_page():
    return FileResponse(STATIC_DIR / "text.html")


@app.get("/learn", include_in_schema=False)
async def learn_page():
    return FileResponse(STATIC_DIR / "learn.html", headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache", "Expires": "0"})


@app.get("/about", include_in_schema=False)
async def about_page():
    return FileResponse(STATIC_DIR / "about.html")


@app.get("/api/health")
async def health():
    alphabet_error = None
    common_sign_error = None
    try:
        X, y = load_alphabet_dataset()
        alphabet_samples = len(X)
        alphabet_labels = sorted({str(label) for label in y if str(label).strip()})
        alphabet_ready = alphabet_samples > 0 and bool(alphabet_labels)
    except RuntimeError as exc:
        alphabet_ready, alphabet_samples, alphabet_labels = False, 0, []
        alphabet_error = str(exc)

    try:
        word_X, word_y = load_word_dataset()
        common_sign_samples = len(word_X)
        common_sign_labels = sorted({str(label) for label in word_y if str(label).strip()})
        common_sign_ready = common_sign_samples > 0 and bool(common_sign_labels)
    except RuntimeError as exc:
        common_sign_ready, common_sign_samples, common_sign_labels = False, 0, []
        common_sign_error = str(exc)

    ready = alphabet_ready and common_sign_ready
    return {
        "status": "ok" if ready else "degraded",
        "ready": ready,
        "service_available": True,
        "service": "Sign Cipher API",
        "recognition_ready": alphabet_ready,
        "samples": alphabet_samples,
        "alphabet_labels": alphabet_labels,
        "common_signs_ready": common_sign_ready,
        "common_sign_samples": common_sign_samples,
        "common_sign_labels": common_sign_labels,
        "errors": {
            "alphabet": alphabet_error,
            "common_signs": common_sign_error
        }
    }


@app.post("/api/predict")
async def predict(request: PredictionRequest):
    try:
        X, y = load_alphabet_dataset()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if len(X) == 0:
        raise HTTPException(status_code=503, detail="Alphabet training dataset is not available on the server.")
    features = np.asarray(request.features, dtype=np.float32)
    if not np.isfinite(features).all():
        raise HTTPException(status_code=422, detail="Feature vector contains invalid numbers.")

    # The original VS Code A-Z model was trained on one 63-value hand
    # vector. The browser sends two slots so either physical hand can be used.
    hands = features.reshape(2, 63)
    active_hands = [hand for hand in hands if np.max(np.abs(hand)) > 1e-6]
    if len(active_hands) != 1:
        return {
            "label": "UNKNOWN",
            "confidence": 0.0,
            "distance": None,
            "samples": len(X),
            "message": "Show one hand at a time."
        }

    # Match the main A-Z recognizer used by the local VS Code app:
    # five nearest samples, majority vote, and the same rejection limits.
    distances = np.linalg.norm(X - active_hands[0], axis=1)
    k = min(5, len(distances))
    nearest = np.argsort(distances)[:k]
    labels, counts = np.unique(y[nearest], return_counts=True)
    best = str(labels[np.argmax(counts)])
    confidence = float(np.max(counts) / k)
    best_distance = float(distances[nearest[0]])

    if best_distance > 1.5 or confidence < 0.4:
        best = "UNKNOWN"
    return {
        "label": best,
        "confidence": confidence,
        "distance": best_distance,
        "samples": len(X)
    }


def _dtw_sequence_distance(reference: np.ndarray, query: np.ndarray) -> float:
    """Compare two 30-frame gestures while allowing modest speed variation."""
    frame_cost = np.sqrt(np.mean(
        (reference[:, None, :] - query[None, :, :]) ** 2,
        axis=2
    ))
    rows, cols = frame_cost.shape
    costs = np.full((rows + 1, cols + 1), np.inf, dtype=np.float32)
    lengths = np.zeros((rows + 1, cols + 1), dtype=np.float32)
    costs[0, 0] = 0.0

    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            options = (
                costs[i - 1, j - 1],
                costs[i - 1, j],
                costs[i, j - 1],
            )
            choice = int(np.argmin(options))
            if choice == 0:
                pi, pj = i - 1, j - 1
            elif choice == 1:
                pi, pj = i - 1, j
            else:
                pi, pj = i, j - 1
            costs[i, j] = frame_cost[i - 1, j - 1] + costs[pi, pj]
            lengths[i, j] = lengths[pi, pj] + 1.0

    return float(costs[rows, cols] / max(1.0, lengths[rows, cols]))


@app.post("/api/predict-common-sign")
async def predict_common_sign(request: WordPredictionRequest):
    try:
        X, y = load_word_dataset()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if len(X) == 0:
        raise HTTPException(status_code=503, detail="Common-sign training data is not available on the server.")
    sequence = np.asarray(request.sequence, dtype=np.float32)
    if sequence.shape != (WORD_SEQUENCE_LENGTH, WORD_FEATURES):
        raise HTTPException(status_code=422, detail="Expected 30 frames of 63 hand landmarks.")
    if not np.isfinite(sequence).all():
        raise HTTPException(status_code=422, detail="Sequence contains invalid numbers.")

    # Keep the existing recognizer for most signs. NO, YES and OKAY are
    # a commonly confused group, so compare their motion with time alignment.
    differences = X - sequence[np.newaxis, :, :]
    distances = np.sqrt(np.mean(differences ** 2, axis=(1, 2)))
    k = min(5, len(distances))
    nearest = np.argsort(distances)[:k]
    labels, counts = np.unique(y[nearest], return_counts=True)
    label = str(labels[np.argmax(counts)])
    confidence = float(np.max(counts) / k)
    distance = float(distances[nearest[0]])

    confusion_group = {"NO", "YES", "OKAY"}
    if label.upper() in confusion_group:
        candidate_indices = np.flatnonzero(np.isin(np.char.upper(y), list(confusion_group)))
        if len(candidate_indices):
            motion_distances = np.asarray([
                _dtw_sequence_distance(X[index], sequence)
                for index in candidate_indices
            ], dtype=np.float32)
            motion_order = np.argsort(motion_distances)
            motion_k = min(5, len(motion_order))
            motion_nearest = motion_order[:motion_k]
            motion_labels = y[candidate_indices[motion_nearest]]
            motion_values, motion_counts = np.unique(motion_labels, return_counts=True)
            motion_label = str(motion_values[np.argmax(motion_counts)])
            motion_confidence = float(np.max(motion_counts) / motion_k)
            motion_distance = float(motion_distances[motion_nearest[0]])

            # Only replace the original answer when the motion-aware match
            # is within the existing distance limit; otherwise reject it.
            if motion_distance <= 0.45:
                label = motion_label
                confidence = motion_confidence
                distance = motion_distance
            else:
                label = "UNCERTAIN"
                confidence = motion_confidence
                distance = motion_distance

    if distance > 0.45:
        label = "UNCERTAIN"
    return {
        "label": label,
        "confidence": confidence,
        "distance": distance,
        "samples": len(X)
    }


@app.get("/api/signs/{letter}", include_in_schema=False)
async def alphabet_sign(letter: str):
    if not re.fullmatch(r"[A-Za-z]", letter):
        raise HTTPException(status_code=404, detail="Sign not found")
    image_path = ROOT / f"{letter.upper()}.jpg"
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Sign image not found")
    return FileResponse(image_path, media_type="image/jpeg", headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache", "Expires": "0"})


@app.post("/api/mediapipe-assets")
def prepare_mediapipe_assets():
    """Prepare local MediaPipe files before the browser imports the runtime."""
    try:
        from web.vendor_mediapipe import ensure_assets
        ensure_assets()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Could not prepare the hand-tracking engine on the server: {exc}"
        ) from exc
    return {"status": "ready"}
