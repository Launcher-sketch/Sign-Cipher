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
DATA_FILE = ROOT / "isl_samples_v2.npz"

app = FastAPI(title="Sign Cipher", description="A sign-language learning and communication project.", version="0.2.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class PredictionRequest(BaseModel):
    features: list[float] = Field(min_length=126, max_length=126)


@lru_cache(maxsize=1)
def load_alphabet_dataset():
    if not DATA_FILE.is_file():
        return np.empty((0, 126), dtype=np.float32), np.empty((0,), dtype=str)
    try:
        with np.load(DATA_FILE, allow_pickle=True) as data:
            X = np.asarray(data["X"], dtype=np.float32)
            y = np.asarray(data["y"]).astype(str)
        if X.ndim != 2 or X.shape[1] != 126 or len(X) != len(y):
            raise ValueError("Unexpected alphabet dataset format")
        return X, y
    except Exception as exc:
        raise RuntimeError(f"Could not load the alphabet dataset: {exc}") from exc


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health():
    try:
        X, _ = load_alphabet_dataset()
        ready = len(X) > 0
        samples = len(X)
    except RuntimeError:
        ready, samples = False, 0
    return {"status": "ok", "service": "Sign Cipher API", "recognition_ready": ready, "samples": samples}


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
    # A one-hand sign can be performed with either physical hand. The
    # training set stores the detected hand in a left/right slot, so compare
    # both slot arrangements for one-hand inputs. Keep two-hand inputs intact.
    blocks = features.reshape(2, 63)
    candidates = [features]
    if np.allclose(blocks[0], 0.0) or np.allclose(blocks[1], 0.0):
        candidates.append(np.concatenate([blocks[1], blocks[0]]))

    best_result = None
    for candidate in candidates:
        distances = np.linalg.norm(X - candidate, axis=1)
        k = min(5, len(distances))
        nearest = np.argsort(distances)[:k]
        values, counts = np.unique(y[nearest], return_counts=True)
        label = str(values[np.argmax(counts)])
        confidence = float(np.max(counts) / k)
        best_distance = float(distances[nearest[0]])
        result = (best_distance, label, confidence)
        if best_result is None or result[0] < best_result[0]:
            best_result = result

    best_distance, best, confidence = best_result
    if best_distance > 1.5 or confidence < 0.4:
        return {
            "label": "UNKNOWN",
            "confidence": confidence,
            "distance": best_distance,
            "samples": len(X)
        }
    return {
        "label": best,
        "confidence": confidence,
        "distance": best_distance,
        "samples": len(X)
    }


@app.get("/api/signs/{letter}", include_in_schema=False)
async def alphabet_sign(letter: str):
    if not re.fullmatch(r"[A-Za-z]", letter):
        raise HTTPException(status_code=404, detail="Sign not found")
    image_path = ROOT / f"{letter.upper()}.jpg"
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Sign image not found")
    return FileResponse(image_path, media_type="image/jpeg")
