from pathlib import Path
import re

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"

app = FastAPI(
    title="Sign Cipher",
    description="A sign-language learning and communication project.",
    version="0.1.0",
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "Sign Cipher API"}


@app.get("/api/signs/{letter}", include_in_schema=False)
async def alphabet_sign(letter: str):
    if not re.fullmatch(r"[A-Za-z]", letter):
        raise HTTPException(status_code=404, detail="Sign not found")

    image_path = ROOT / f"{letter.upper()}.jpg"
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Sign image not found")

    return FileResponse(image_path, media_type="image/jpeg")
