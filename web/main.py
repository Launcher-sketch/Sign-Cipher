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


class PredictionRequest(BaseModel):
    features: list[float] = Field(min_length=126, max_length=126)


class WordPredictionRequest(BaseModel):
    sequence: list[list[float]] = Field(min_length=WORD_SEQUENCE_LENGTH, max_length=WORD_SEQUENCE_LENGTH)


@lru_cache(maxsize=1)
def load_alphabet_dataset():
    if not DATA_FILE.is_file():
        return np.empty((0, 126), dtype=np.float32), np.empty((0,), dtype=str)
    try:
        with np.load(DATA_FILE, allow_pickle=True) as data:
            X = np.asarray(data["X"], dtype=np.float32)
            y = np.asarray(data["y"]).astype(str)
        if X.ndim != 2 or X.shape[1] != 63 or len(X) != len(y):
            raise ValueError("Unexpected alphabet dataset format")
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
    try:
        X, _ = load_alphabet_dataset()
        ready, samples = len(X) > 0, len(X)
    except RuntimeError:
        ready, samples = False, 0
    try:
        word_X, _ = load_word_dataset()
        word_ready, word_samples = len(word_X) > 0, len(word_X)
    except RuntimeError:
        word_ready, word_samples = False, 0
    return {
        "status": "ok",
        "service": "Sign Cipher API",
        "recognition_ready": ready,
        "samples": samples,
        "common_signs_ready": word_ready,
        "common_sign_samples": word_samples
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

    # Match the original VS Code word recognizer's five-neighbor vote.
    differences = X - sequence[np.newaxis, :, :]
    distances = np.sqrt(np.mean(differences ** 2, axis=(1, 2)))
    k = min(5, len(distances))
    nearest = np.argsort(distances)[:k]
    labels, counts = np.unique(y[nearest], return_counts=True)
    label = str(labels[np.argmax(counts)])
    confidence = float(np.max(counts) / k)
    distance = float(distances[nearest[0]])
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
