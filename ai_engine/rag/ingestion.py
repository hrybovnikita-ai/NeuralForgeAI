"""Extract page/record-aware text without storing original uploads."""
import json
import re
import zipfile
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

MAX_BYTES = 10 * 1024 * 1024
MAX_CHARS = 500_000


def extract(name: str, data: bytes) -> list[tuple[str, str]]:
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Upload a nonempty file up to 10 MiB.")
    suffix = Path(name).suffix.lower()
    sections = []
    try:
        if suffix == ".pdf":
            from pypdf import PdfReader

            pdf = PdfReader(BytesIO(data))
            if pdf.is_encrypted or len(pdf.pages) > 300:
                raise ValueError("Use an unlocked PDF with at most 300 pages.")
            for i, page in enumerate(pdf.pages, 1):
                sections.append((f"Page {i}", page.extract_text() or ""))
        elif suffix == ".docx":
            with zipfile.ZipFile(BytesIO(data)) as archive:
                if archive.getinfo("word/document.xml").file_size > 16 * 1024**2:
                    raise ValueError("DOCX contents too large.")
                xml = archive.read("word/document.xml")
            if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
                raise ValueError("Unsupported XML declarations.")
            root = ElementTree.fromstring(xml)
            ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
            paragraphs = ["".join(t.text or "" for t in p.iter(ns + "t"))
                          for p in root.iter(ns + "p")]
            sections.append(("Document", "\n\n".join(paragraphs)))
        elif suffix == ".json":
            obj = json.loads(data.decode("utf-8-sig"))
            for i, row in enumerate(obj if isinstance(obj, list) else [obj], 1):
                sections.append((f"Record {i}", json.dumps(row, ensure_ascii=False, indent=2)))
        elif suffix in {".txt", ".md"}:
            sections.append(("Document", data.decode("utf-8-sig")))
        else:
            raise ValueError("Expected PDF, DOCX, TXT, Markdown or JSON.")
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid UTF-8 text or JSON.") from exc
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Cannot read document. Check its format and encryption.") from exc
    sections = [(label, text.strip()) for label, text in sections if text.strip()]
    if not sections or any("\0" in text for _, text in sections):
        raise ValueError("No usable text found. Scans require OCR before upload.")
    if sum(len(text) for _, text in sections) > MAX_CHARS:
        raise ValueError("Limit extracted text to 500,000 characters.")
    return sections


def chunks(text, tokenizer):
    """Prefer paragraphs and sentences near the token limit; retain 16 tokens."""
    text = re.sub(r"[^\S\n]+", " ", text.replace("\r\n", "\n")).strip()
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    start = 0
    while start < len(offsets):
        end = min(start + 116, len(offsets))
        if end < len(offsets):
            for pattern in (r"\n\s*\n", r"[.!?。！？]\s*", r"\s"):
                boundary = next((i for i in range(end, start + 62, -1)
                                 if re.search(pattern, text[offsets[i-1][1]-1:offsets[i][0]])), None)
                if boundary:
                    end = boundary
                    break
        part = text[offsets[start][0]:offsets[end-1][1]].strip()
        if part:
            yield part
        if end == len(offsets):
            break
        start = end - 16
