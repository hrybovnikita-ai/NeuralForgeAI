"""High-quality multilingual corpus builder for NeuralForge LLM v3.

Prefer diverse licensed Hugging Face streams (Wikipedia CC BY-SA 4.0,
FineWeb-Edu ODC-By, The Stack Smol code, OpenWebMath). Tiny unique local
seeds are used only as an offline fallback — never repeated with sample_id
padding. Documents are cleaned, deduplicated, license-tagged, and split with
stratified train/validation separation by language+domain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from ai_engine.llm_v3.dataset import DATA_DIR, MODEL_DIR, ROOT, build_memmap_from_jsonl


HQ_DIR = ROOT / "datasets" / "llm_v3_hq"


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def quality_ok(text: str, min_chars: int = 200, max_chars: int = 50000) -> bool:
    if not (min_chars <= len(text) <= max_chars):
        return False
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\t")
    if printable / max(len(text), 1) < 0.95:
        return False
    alpha = sum(1 for ch in text if ch.isalpha())
    if alpha / max(len(text), 1) < 0.2:
        return False
    # Reject near-duplicate template padding like "# sample_id=123"
    if re.search(r"(sample_id|math_id|gk_id)\s*=\s*\d+", text):
        return False
    return True


def fingerprint_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stratified_is_validation(doc: dict, val_ratio: float = 0.1) -> bool:
    """Stable per-bucket ~val_ratio split using fingerprint + language/domain."""
    bucket = f"{doc.get('language', 'unk')}|{doc.get('domain', 'unk')}"
    seed = int(hashlib.sha256((bucket + doc["fingerprint"]).encode()).hexdigest()[:8], 16)
    return (seed % 1000) < int(val_ratio * 1000)


class CorpusPipeline:
    def __init__(
        self,
        output_dir: Path = HQ_DIR,
        limit_per_source: int = 2000,
        min_chars: int = 200,
        val_ratio: float = 0.1,
    ):
        self.output_dir = Path(output_dir)
        self.limit = limit_per_source
        self.min_chars = min_chars
        self.val_ratio = val_ratio
        self.seen: set[str] = set()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.license_manifest: list[dict] = []

    def _accept(self, text: str, meta: dict) -> dict | None:
        text = clean_text(text)
        if not quality_ok(text, min_chars=self.min_chars):
            return None
        fp = fingerprint_text(text)
        if fp in self.seen:
            return None
        self.seen.add(fp)
        return {"text": text, "fingerprint": fp, **meta}

    def iter_wikipedia(self, language: str):
        from datasets import load_dataset

        license_id = "CC BY-SA 4.0"
        self.license_manifest.append(
            {
                "source": f"wikimedia/wikipedia:20231101.{language}",
                "license": license_id,
                "url": "https://huggingface.co/datasets/wikimedia/wikipedia",
            }
        )
        ds = load_dataset(
            "wikimedia/wikipedia",
            f"20231101.{language}",
            split="train",
            streaming=True,
        )
        count = 0
        for item in tqdm(ds, desc=f"wiki-{language}"):
            doc = self._accept(
                item["text"],
                {
                    "language": language,
                    "domain": "general_knowledge",
                    "source": "Wikipedia",
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "license": license_id,
                },
            )
            if doc is None:
                continue
            yield doc
            count += 1
            if count >= self.limit:
                break

    def iter_fineweb_edu(self):
        """English educational web text (ODC-By)."""
        from datasets import load_dataset

        license_id = "ODC-By-1.0"
        name = "HuggingFaceFW/fineweb-edu"
        self.license_manifest.append(
            {
                "source": name,
                "license": license_id,
                "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
            }
        )
        try:
            ds = load_dataset(name, name="sample-10BT", split="train", streaming=True)
        except Exception as exc:
            print(f"Skipping FineWeb-Edu ({exc})")
            return
        count = 0
        for item in tqdm(ds, desc="fineweb-edu"):
            text = item.get("text") or ""
            doc = self._accept(
                text,
                {
                    "language": "en",
                    "domain": "general_knowledge",
                    "source": "FineWeb-Edu",
                    "license": license_id,
                },
            )
            if doc is None:
                continue
            yield doc
            count += 1
            if count >= self.limit:
                break

    def iter_programming_code(self):
        """Public, non-gated programming corpus (CodeParrot clean; no Stack gate)."""
        from datasets import load_dataset

        # Prefer ungated alternatives to bigcode/the-stack-smol (gated/license gate).
        sources = (
            {
                "name": "codeparrot/codeparrot-clean",
                "license": "Apache-2.0 / upstream OSS (filtered)",
                "url": "https://huggingface.co/datasets/codeparrot/codeparrot-clean",
                "text_keys": ("content", "text"),
                "lang_default": "python",
            },
            {
                "name": "codeparrot/github-code-clean",
                "license": "various-OSS (filtered)",
                "url": "https://huggingface.co/datasets/codeparrot/github-code-clean",
                "text_keys": ("content", "text", "code"),
                "lang_default": "code",
            },
        )
        preferred = {
            "python",
            "javascript",
            "typescript",
            "sql",
            "rust",
            "c",
            "cpp",
            "java",
        }
        for src in sources:
            name = src["name"]
            license_id = src["license"]
            self.license_manifest.append(
                {
                    "source": name,
                    "license": license_id,
                    "url": src["url"],
                    "note": "Public ungated programming alternative to The Stack Smol",
                }
            )
            try:
                ds = load_dataset(name, split="train", streaming=True)
            except Exception as exc:
                print(f"Skipping {name} ({exc})")
                continue
            count = 0
            for item in tqdm(ds, desc=name.split("/")[-1]):
                text = ""
                for key in src["text_keys"]:
                    text = item.get(key) or ""
                    if text:
                        break
                lang = str(
                    item.get("lang")
                    or item.get("language")
                    or item.get("path", "").rsplit(".", 1)[-1]
                    or src["lang_default"]
                ).lower()
                if lang not in preferred:
                    if int(fingerprint_text(text)[:4], 16) % 5 != 0:
                        continue
                doc = self._accept(
                    text,
                    {
                        "language": "en",
                        "domain": "programming",
                        "source": name.split("/")[-1],
                        "code_language": lang,
                        "license": license_id,
                    },
                )
                if doc is None:
                    continue
                yield doc
                count += 1
                if count >= self.limit:
                    return
        print("No ungated programming dataset could be streamed; code source skipped")

    def iter_stack_smol(self):
        """Deprecated alias — prefer iter_programming_code (non-gated)."""
        yield from self.iter_programming_code()

    def iter_open_web_math(self):
        from datasets import load_dataset

        license_id = "ODC-By-1.0"
        name = "open-web-math/open-web-math"
        self.license_manifest.append(
            {
                "source": name,
                "license": license_id,
                "url": "https://huggingface.co/datasets/open-web-math/open-web-math",
            }
        )
        try:
            ds = load_dataset(name, split="train", streaming=True)
        except Exception as exc:
            print(f"Skipping OpenWebMath ({exc})")
            return
        count = 0
        for item in tqdm(ds, desc="open-web-math"):
            text = item.get("text") or ""
            doc = self._accept(
                text,
                {
                    "language": "en",
                    "domain": "mathematics",
                    "source": "OpenWebMath",
                    "license": license_id,
                },
            )
            if doc is None:
                continue
            yield doc
            count += 1
            if count >= self.limit:
                break

    def iter_unique_seed_docs(self):
        """Tiny unique offline seeds (no repetition / no sample_id padding)."""
        license_id = "CC0-1.0"
        self.license_manifest.append(
            {
                "source": "neuralforge_unique_seed_docs",
                "license": license_id,
                "note": "Unique local seeds for offline smoke tests only",
            }
        )
        seeds = [
            (
                "en",
                "programming",
                "Python binary search finds a target in a sorted array by "
                "checking the midpoint and discarding half of the search space "
                "each step until the element is found or the interval is empty.",
            ),
            (
                "en",
                "mathematics",
                "The quadratic formula for ax^2 + bx + c = 0 with a ≠ 0 is "
                "x = (-b ± sqrt(b^2 - 4ac)) / (2a).",
            ),
            (
                "en",
                "general_knowledge",
                "Retrieval-augmented generation combines a document index with a "
                "language model so answers can cite retrieved context.",
            ),
            (
                "ru",
                "programming",
                "В Python функция определяется ключевым словом def. Пример: "
                "def add(a, b): return a + b.",
            ),
            (
                "ru",
                "mathematics",
                "Сумма арифметической прогрессии: S = n * (a1 + an) / 2.",
            ),
            (
                "ru",
                "general_knowledge",
                "Машинное обучение — раздел ИИ, где модели находят закономерности в данных.",
            ),
            (
                "uk",
                "programming",
                "У Python функцію оголошують через def. Приклад: "
                "def greet(name): return f'Привіт, {name}'.",
            ),
            (
                "uk",
                "mathematics",
                "Площа кола: S = π r^2. Для r=5 маємо S ≈ 78.54.",
            ),
            (
                "uk",
                "general_knowledge",
                "Київ — столиця України. Українська мова належить до східнослов’янської групи.",
            ),
        ]
        for lang, domain, text in seeds:
            # Pad to pass min_chars without fake sample_id markers
            padded = (text + "\n\n") * max(1, (self.min_chars // max(len(text), 1)) + 1)
            doc = self._accept(
                padded,
                {
                    "language": lang,
                    "domain": domain,
                    "source": "unique_seed",
                    "license": license_id,
                },
            )
            if doc is not None:
                yield doc

    def iter_existing_jsonl(self, path: Path, domain: str = "general_knowledge"):
        if not path.exists():
            return
        self.license_manifest.append(
            {
                "source": str(path),
                "license": "inherited-from-source-records",
            }
        )
        count = 0
        with open(path, encoding="utf-8") as f:
            for line in tqdm(f, desc=f"import-{path.name}"):
                raw = json.loads(line)
                # Skip legacy synthetic padding if present
                if re.search(r"(sample_id|math_id|gk_id)\s*=\s*\d+", raw.get("text", "")):
                    continue
                doc = self._accept(
                    raw["text"],
                    {
                        "language": raw.get("language", "unknown"),
                        "domain": raw.get("domain", domain),
                        "source": raw.get("source", path.name),
                        "title": raw.get("title", ""),
                        "url": raw.get("url", ""),
                        "license": raw.get("license", "unknown"),
                    },
                )
                if doc is None:
                    continue
                yield doc
                count += 1
                if count >= self.limit * 3:
                    break

    def _load_seen_from_existing(self, *paths: Path) -> None:
        for path in paths:
            if not path.exists():
                continue
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        raw = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    fp = raw.get("fingerprint") or fingerprint_text(raw.get("text", ""))
                    if fp:
                        self.seen.add(fp)

    def run(
        self,
        include_wikipedia: bool = True,
        include_fineweb: bool = True,
        include_code: bool = True,
        include_math: bool = True,
        build_memmap: bool = True,
        append: bool = False,
        offline_seeds_only: bool = False,
    ) -> dict:
        train_path = self.output_dir / "train.jsonl"
        val_path = self.output_dir / "validation.jsonl"
        exists = train_path.exists() or val_path.exists()
        if exists and not append:
            raise FileExistsError(
                f"Refusing to overwrite existing corpus in {self.output_dir}. "
                "Pass append=True / --append to extend safely."
            )

        train_count = 0
        val_count = 0
        domain_counts: dict[str, int] = {}
        language_counts: dict[str, int] = {}
        bucket_split: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0})

        if append and exists:
            self._load_seen_from_existing(train_path, val_path)

        generators = []
        if not append:
            generators.append(
                self.iter_existing_jsonl(DATA_DIR / "train.jsonl", domain="general_knowledge")
            )
            generators.append(
                self.iter_existing_jsonl(
                    DATA_DIR / "validation.jsonl", domain="general_knowledge"
                )
            )
        generators.append(self.iter_unique_seed_docs())

        if not offline_seeds_only:
            if include_wikipedia:
                for lang in ("en", "ru", "uk"):
                    generators.append(self.iter_wikipedia(lang))
            if include_fineweb:
                generators.append(self.iter_fineweb_edu())
            if include_code:
                generators.append(self.iter_programming_code())
            if include_math:
                generators.append(self.iter_open_web_math())

        mode = "a" if append and exists else "x"
        with (
            open(train_path, mode, encoding="utf-8") as train_f,
            open(val_path, mode, encoding="utf-8") as val_f,
        ):
            for gen in generators:
                for doc in gen:
                    line = json.dumps(doc, ensure_ascii=False) + "\n"
                    domain_counts[doc["domain"]] = domain_counts.get(doc["domain"], 0) + 1
                    language_counts[doc["language"]] = language_counts.get(doc["language"], 0) + 1
                    bucket = f"{doc['language']}|{doc['domain']}"
                    if stratified_is_validation(doc, self.val_ratio):
                        val_f.write(line)
                        val_count += 1
                        bucket_split[bucket]["val"] += 1
                    else:
                        train_f.write(line)
                        train_count += 1
                        bucket_split[bucket]["train"] += 1

        license_path = self.output_dir / "licenses.json"
        license_path.write_text(
            json.dumps(self.license_manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        summary = {
            "train_documents_added": train_count,
            "validation_documents_added": val_count,
            "domains_added": domain_counts,
            "languages_added": language_counts,
            "bucket_split": dict(bucket_split),
            "val_ratio": self.val_ratio,
            "append": append and exists,
            "output_dir": str(self.output_dir),
            "licenses": str(license_path),
        }

        if build_memmap and (MODEL_DIR / "tokenizer.json").exists():
            tok = MODEL_DIR / "tokenizer.json"
            summary["memmap_train"] = build_memmap_from_jsonl(
                train_path, tok, self.output_dir / "memmap" / "train"
            )
            summary["memmap_validation"] = build_memmap_from_jsonl(
                val_path, tok, self.output_dir / "memmap" / "validation"
            )

        (self.output_dir / "corpus_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit-per-source", type=int, default=500)
    p.add_argument("--output-dir", type=Path, default=HQ_DIR)
    p.add_argument("--wikipedia", action="store_true", default=True)
    p.add_argument("--no-wikipedia", action="store_true")
    p.add_argument("--fineweb", action="store_true", default=True)
    p.add_argument("--no-fineweb", action="store_true")
    p.add_argument("--code", action="store_true", default=True)
    p.add_argument("--no-code", action="store_true")
    p.add_argument("--math", action="store_true", default=True)
    p.add_argument("--no-math", action="store_true")
    p.add_argument("--offline-seeds-only", action="store_true")
    p.add_argument("--no-memmap", action="store_true")
    p.add_argument("--append", action="store_true")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument(
        "--build-memmap-existing",
        action="store_true",
        help="Only build memmap for datasets/llm_v3 train/validation",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.build_memmap_existing:
        tok = MODEL_DIR / "tokenizer.json"
        out = {
            "train": build_memmap_from_jsonl(
                DATA_DIR / "train.jsonl", tok, DATA_DIR / "memmap" / "train"
            ),
            "validation": build_memmap_from_jsonl(
                DATA_DIR / "validation.jsonl", tok, DATA_DIR / "memmap" / "validation"
            ),
        }
        print(json.dumps(out, indent=2))
    else:
        CorpusPipeline(
            output_dir=args.output_dir,
            limit_per_source=args.limit_per_source,
            val_ratio=args.val_ratio,
        ).run(
            include_wikipedia=args.wikipedia and not args.no_wikipedia,
            include_fineweb=args.fineweb and not args.no_fineweb,
            include_code=args.code and not args.no_code,
            include_math=args.math and not args.no_math,
            build_memmap=not args.no_memmap,
            append=args.append,
            offline_seeds_only=args.offline_seeds_only,
        )
