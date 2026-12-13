"""Fetch pinned MediaPipe web runtime assets during the Render build.

Keeping these files on the Sign Cipher origin avoids client-side CDN import failures.
"""
from pathlib import Path
from io import BytesIO
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "web" / "static" / "vendor" / "mediapipe"
WASM_DIR = VENDOR / "wasm"
PACKAGE_URL = "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-0.10.22.tgz"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
HEADERS = {"User-Agent": "SignCipher-build/1.0"}

def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    if not data:
        raise RuntimeError(f"Downloaded an empty file from {url}")
    return data

def main() -> None:
    WASM_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading pinned MediaPipe Tasks Vision 0.10.22 package…")
    archive = tarfile.open(fileobj=BytesIO(fetch(PACKAGE_URL)), mode="r:gz")
    written = []
    for member in archive.getmembers():
        if not member.isfile():
            continue
        if member.name == "package/vision_bundle.mjs":
            target = VENDOR / "vision_bundle.mjs"
        elif member.name.startswith("package/wasm/"):
            relative = Path(member.name).relative_to("package/wasm")
            if ".." in relative.parts:
                continue
            target = WASM_DIR / relative
        else:
            continue
        source = archive.extractfile(member)
        if source is None:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read())
        written.append(target)
    archive.close()
    if not (VENDOR / "vision_bundle.mjs").is_file():
        raise RuntimeError("MediaPipe archive did not contain vision_bundle.mjs")
    wasm_files = list(WASM_DIR.glob("*.wasm"))
    if not wasm_files:
        raise RuntimeError("MediaPipe archive did not contain WASM binaries")
    print(f"Installed MediaPipe module and {len(written) - 1} WASM support files.")

    model_path = VENDOR / "hand_landmarker.task"
    if not model_path.is_file() or model_path.stat().st_size < 1_000_000:
        print("Downloading the official Hand Landmarker model…")
        model_data = fetch(MODEL_URL)
        if len(model_data) < 1_000_000:
            raise RuntimeError("Downloaded Hand Landmarker model is unexpectedly small")
        temporary = model_path.with_suffix(".task.tmp")
        temporary.write_bytes(model_data)
        temporary.replace(model_path)
    print(f"MediaPipe assets ready ({model_path.stat().st_size:,}-byte model).")

if __name__ == "__main__":
    main()
