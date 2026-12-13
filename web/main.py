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


@app.get("/camera", include_in_schema=False)
async def camera_page():
    return FileResponse(STATIC_DIR / "camera.html")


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
    # A one-hand sign can be performed with either physical hand. Compare
    # both feature-slot arrangements for one-hand inputs.
    blocks = features.reshape(2, 63)
    candidates = [features]
    if np.allclose(blocks[0], 0.0) or np.allclose(blocks[1], 0.0):
        candidates.append(np.concatenate([blocks[1], blocks[0]]))

    best_result = None
    for candidate in candidates:
        distances = np.linalg.norm(X - candidate, axis=1)
        k = min(5, len(distances))
        nearest = np.argsort(distances)[:k]
        neighbour_labels = y[nearest]

        # Score each letter by its own closest examples. This prevents a
        # dense cluster of near-duplicate samples for one letter from
        # winning only because it occupies more of the nearest-neighbour list.
        class_scores = []
        for class_label in np.unique(y):
            class_distances = np.sort(distances[y == class_label])
            score = float(np.mean(class_distances[:min(3, len(class_distances))]))
            class_scores.append((score, str(class_label)))
        class_scores.sort(key=lambda item: item[0])

        best_score, best = class_scores[0]
        # Confidence reflects how many of the closest individual samples
        # agree with the class-score winner, not merely the strongest class.
        confidence = float(np.sum(neighbour_labels == best) / k)
        best_distance = float(distances[nearest[0]])
        alternatives = [
            {"label": label, "distance": round(score, 4)}
            for score, label in class_scores[:3]
        ]
        result = (best_score, best_distance, best, confidence, alternatives)
        if best_result is None or result[0] < best_result[0]:
            best_result = result

    best_score, best_distance, best, confidence, alternatives = best_result
    response = {
        "label": best,
        "confidence": confidence,
        "distance": best_distance,
        "class_score": best_score,
        "alternatives": alternatives,
        "samples": len(X)
    }
    if best_distance > 1.5 or confidence < 0.4:
        response["label"] = "UNKNOWN"
    return response


@app.get("/api/signs/{letter}", include_in_schema=False)
async def alphabet_sign(letter: str):
    if not re.fullmatch(r"[A-Za-z]", letter):
        raise HTTPException(status_code=404, detail="Sign not found")
    image_path = ROOT / f"{letter.upper()}.jpg"
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Sign image not found")
    return FileResponse(image_path, media_type="image/jpeg", headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache", "Expires": "0"})
