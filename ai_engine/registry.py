"""Read-only structural checks. Never unpickle tensors during discovery."""
import json
import zipfile
from pathlib import Path

VISION = {"mnist_model": "mnist", "resnet_model": "cifar10", "transfer_model": "transfer"}
QWEN = "qwen25_1_5b_lora"


def check(path: Path, tokenizer: Path | None = None) -> str | None:
    try:
        if not path.is_file():
            return "Missing weights"
        if path.suffix == ".safetensors":
            with path.open("rb") as file:
                length = int.from_bytes(file.read(8), "little")
                if not 0 < length <= 4_194_304:
                    return "Invalid tensor header"
                header = json.loads(file.read(length))
                spans = sorted(v["data_offsets"] for k, v in header.items() if k != "__metadata__")
                end = 0
                for start, stop in spans:
                    if start != end or stop < start:
                        return "Invalid tensor offsets"
                    end = stop
                if not end or file.tell() + end != path.stat().st_size:
                    return "Incomplete tensors"
        else:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                if not any(n.endswith("/data.pkl") for n in names) or not any("/data/" in n for n in names):
                    return "Missing tensor records"
        if path.name.startswith("adapter_model"):
            config = json.loads(path.with_name("adapter_config.json").read_bytes())
            if config.get("peft_type") != "LORA" or config.get("base_model_name_or_path") != "Qwen/Qwen2.5-1.5B-Instruct":
                return "Unexpected adapter configuration"
        if tokenizer and (not tokenizer.is_file() or not tokenizer.stat().st_size):
            return "Missing tokenizer"
    except (OSError, ValueError, TypeError, AttributeError, KeyError, zipfile.BadZipFile):
        return "Unreadable or incomplete checkpoint"
    return None


def discover(root: Path) -> list[dict]:
    rows = []

    def add(path, family, model=None, tokenizer=None):
        issue = check(path, tokenizer)
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        rows.append(dict(path=path.relative_to(root).as_posix(), family=family,
                         model=model if not issue else None, issue=issue, size_mb=round(size / 1048576, 2)))

    for path in sorted(root.glob("*.pt")):
        if path.stem in VISION or path.name == "cnn_model.pt":
            add(path, "Vision", VISION.get(path.stem))
        elif path.name.startswith("llm"):
            chat = path.stem.startswith("llm_v2_sft")
            add(path, "LLM", path.stem if chat else None, root / "llm_v2_tokenizer.json" if chat else None)
    for path in sorted(root.glob("llm_v3*/*.pt")):
        run = path.parent.name
        chat = path.name == "best.pt" and (run == "llm_v3" or run.startswith("llm_v3_sft"))
        add(path, "LLM", run if chat else None, root / "llm_v3/tokenizer.json" if chat else None)
    for run in sorted(root.glob(QWEN + "*")):
        for folder in [run, *sorted(run.glob("checkpoint-*"))]:
            if folder == run and not any(folder.glob("adapter*")):
                continue
            path = folder / "adapter_model.safetensors"
            if not path.exists() and path.with_suffix(".bin").exists():
                path = path.with_suffix(".bin")
            model = folder.relative_to(root).as_posix().replace(QWEN, "qwen2.5-1.5b-lora", 1)
            add(path, "LoRA", model.replace("_", "-").replace("/", "-"))
    return rows
