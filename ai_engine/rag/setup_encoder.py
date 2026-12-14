"""One-time, key-free installation. Never overwrite existing model files."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2] / "storage" / "rag_v2"
MODEL = "Xenova/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "2c4055b12046f11709e9df2c122e59ffbdc2f900"
CACHE = ROOT / REVISION
FILES = {
    "tokenizer.json": "b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441",
    "onnx/model_quantized.onnx": "66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc",
}


def install():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = CACHE / Path(name).name
        if path.exists():
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Unexpected existing file: {path}")
            continue
        with urlopen(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", timeout=90) as response:
            data = response.read(120_000_000)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum failed for {name}")
        with path.open("xb") as f:
            f.write(data)
        print("Verified", name)


if __name__ == "__main__":
    install()
