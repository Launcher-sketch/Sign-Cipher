"""Download pinned MediaPipe assets onto the app server on first camera use."""
from pathlib import Path
from io import BytesIO
import tarfile
import threading
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "web" / "static" / "vendor" / "mediapipe"
WASM_DIR = VENDOR / "wasm"
PACKAGE_URL = "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-0.10.22-rc.20250304.tgz"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
HEADERS = {"User-Agent": "SignCipher/1.0"}
_DOWNLOAD_LOCK = threading.Lock()


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
    except Exception as exc:
        raise RuntimeError(f"Download failed from {url}: {exc}") from exc
    if not data:
        raise RuntimeError(f"Downloaded an empty file from {url}")
    return data


def ensure_assets() -> None:
    """Download once, then serve the runtime and model from /static."""
    with _DOWNLOAD_LOCK:
        module_path = VENDOR / "vision_bundle.mjs"
        model_path = VENDOR / "hand_landmarker.task"
        wasm_files = list(WASM_DIR.glob("*.wasm")) if WASM_DIR.is_dir() else []
        if module_path.is_file() and model_path.is_file() and model_path.stat().st_size > 1_000_000 and wasm_files:
            return

        VENDOR.mkdir(parents=True, exist_ok=True)
        WASM_DIR.mkdir(parents=True, exist_ok=True)

        if not module_path.is_file() or not wasm_files:
            print("Downloading pinned MediaPipe Tasks Vision 0.10.22…")
            archive = tarfile.open(fileobj=BytesIO(fetch(PACKAGE_URL)), mode="r:gz")
            written = []
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                if member.name == "package/vision_bundle.mjs":
                    target = module_path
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
            wasm_files = list(WASM_DIR.glob("*.wasm"))
            if not module_path.is_file() or not wasm_files:
                raise RuntimeError("MediaPipe package download did not contain its module and WASM binaries")
            print(f"Installed MediaPipe module and {len(written) - 1} WASM support files.")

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
    ensure_assets()
