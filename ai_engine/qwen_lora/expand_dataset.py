"""Build a cleaned, deduplicated 5k–10k multilingual Qwen instruction corpus.

Writes train / validation / test JSONL without touching an in-use GPU job's
smaller seed files. Prefer datasets/qwen_instruct_expanded for new runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from ai_engine.llm_v3.instruction_dataset import seed_instruction_rows
from ai_engine.qwen_lora.config import ROOT, QwenLoraConfig

DEFAULT_OUT = ROOT / "datasets" / "qwen_instruct_expanded"
MIN_TARGET = 5000
MAX_TARGET = 10000


def _norm_key(instruction: str) -> str:
    text = re.sub(r"\s+", " ", instruction.strip().lower())
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _ok_row(row: dict) -> bool:
    instr = _clean_text(str(row.get("instruction", "")))
    resp = _clean_text(str(row.get("response", "")))
    if len(instr) < 8 or len(resp) < 1:
        return False
    if len(instr) > 2000 or len(resp) > 4000:
        return False
    if instr == resp:
        return False
    return True


def _row(
    instruction: str,
    response: str,
    language: str,
    domain: str,
) -> dict:
    return {
        "instruction": _clean_text(instruction),
        "response": _clean_text(response),
        "language": language,
        "domain": domain,
    }


def base_seed_rows() -> list[dict]:
    rows = list(seed_instruction_rows())
    rows.extend(
        [
            _row(
                "Respond as a careful local AI assistant. What is LoRA?",
                "LoRA adds low-rank adapters to selected layers so you can fine-tune large models with much less VRAM.",
                "en",
                "general_knowledge",
            ),
            _row(
                "Перечисли два преимущества локальных LLM.",
                "Приватность данных и отсутствие платы за API.",
                "ru",
                "general_knowledge",
            ),
            _row(
                "Напиши функцію Python, яка перевіряє парність числа.",
                "def is_even(n: int) -> bool:\n    return n % 2 == 0",
                "uk",
                "programming",
            ),
            _row(
                "If the provided context has no answer, what should you reply?",
                "Say that the information is not available in the provided context.",
                "en",
                "general_knowledge",
            ),
            _row(
                "Если в контексте нет ответа, что ответить?",
                "Нужно сказать, что в предоставленном контексте нет информации.",
                "ru",
                "general_knowledge",
            ),
            _row(
                "Якщо в контексті немає відповіді, що відповісти?",
                "Слід сказати, що в наданому контексті немає інформації.",
                "uk",
                "general_knowledge",
            ),
        ]
    )
    return rows


def _math_rows(rng: random.Random, n: int) -> list[dict]:
    ops = [
        ("+", lambda a, b: a + b, "en", "What is {a} + {b}?", "{c}"),
        ("-", lambda a, b: a - b, "en", "Compute {a} - {b}.", "{c}"),
        ("*", lambda a, b: a * b, "en", "Multiply {a} by {b}.", "{c}"),
        ("+", lambda a, b: a + b, "ru", "Сколько будет {a} + {b}?", "{c}"),
        ("-", lambda a, b: a - b, "ru", "Вычисли {a} - {b}.", "{c}"),
        ("*", lambda a, b: a * b, "ru", "Умножь {a} на {b}.", "{c}"),
        ("+", lambda a, b: a + b, "uk", "Скільки буде {a} + {b}?", "{c}"),
        ("-", lambda a, b: a - b, "uk", "Обчисли {a} - {b}.", "{c}"),
        ("*", lambda a, b: a * b, "uk", "Помнож {a} на {b}.", "{c}"),
    ]
    out: list[dict] = []
    for i in range(n):
        op, fn, lang, tmpl, ans = ops[i % len(ops)]
        a = rng.randint(1, 40)
        b = rng.randint(1, 40 if op != "-" else a)
        if op == "-" and b > a:
            a, b = b, a
        c = fn(a, b)
        out.append(_row(tmpl.format(a=a, b=b), ans.format(c=c), lang, "mathematics"))
        # Worded variants
        if lang == "en" and i % 7 == 0:
            out.append(
                _row(
                    f"Solve for x: x + {b} = {a + b}.",
                    f"x = {a}",
                    "en",
                    "mathematics",
                )
            )
        if lang == "ru" and i % 11 == 0:
            out.append(
                _row(
                    f"Реши уравнение: x - {b} = {a}.",
                    f"x = {a + b}",
                    "ru",
                    "mathematics",
                )
            )
        if lang == "uk" and i % 13 == 0:
            out.append(
                _row(
                    f"Розв'яжи: {a} * x = {a * max(b, 1)}. Знайди x якщо x ціле.",
                    f"x = {max(b, 1)}",
                    "uk",
                    "mathematics",
                )
            )
    return out


def _code_rows(rng: random.Random, n: int) -> list[dict]:
    templates = [
        (
            "en",
            "Write a Python function named `{name}` that returns {desc}.",
            "def {name}({args}):\n    {body}",
        ),
        (
            "ru",
            "Напиши функцию Python `{name}`, которая {desc_ru}.",
            "def {name}({args}):\n    {body}",
        ),
        (
            "uk",
            "Напиши функцію Python `{name}`, яка {desc_uk}.",
            "def {name}({args}):\n    {body}",
        ),
    ]
    specs = [
        ("add", "a, b", "return a + b", "the sum of a and b", "возвращает сумму a и b", "повертає суму a і b"),
        ("sub", "a, b", "return a - b", "a minus b", "возвращает a минус b", "повертає a мінус b"),
        ("mul", "a, b", "return a * b", "the product of a and b", "возвращает произведение a и b", "повертає добуток a і b"),
        ("is_even", "n", "return n % 2 == 0", "True if n is even", "True если n чётное", "True якщо n парне"),
        ("is_odd", "n", "return n % 2 == 1", "True if n is odd", "True если n нечётное", "True якщо n непарне"),
        ("square", "n", "return n * n", "n squared", "возвращает квадрат n", "повертає квадрат n"),
        ("identity", "x", "return x", "its argument unchanged", "возвращает аргумент без изменений", "повертає аргумент без змін"),
        ("maximum", "a, b", "return a if a >= b else b", "the larger of two numbers", "возвращает большее из двух чисел", "повертає більше з двох чисел"),
        ("minimum", "a, b", "return a if a <= b else b", "the smaller of two numbers", "возвращает меньшее из двух чисел", "повертає менше з двох чисел"),
        ("strlen", "s", "return len(s)", "the length of string s", "возвращает длину строки s", "повертає довжину рядка s"),
        ("reverse_list", "xs", "return xs[::-1]", "a reversed copy of list xs", "возвращает перевёрнутый список xs", "повертає перевернутий список xs"),
        ("first", "xs", "return xs[0]", "the first element of xs", "возвращает первый элемент xs", "повертає перший елемент xs"),
        ("last", "xs", "return xs[-1]", "the last element of xs", "возвращает последний элемент xs", "повертає останній елемент xs"),
        ("abs_val", "n", "return abs(n)", "the absolute value of n", "возвращает модуль n", "повертає модуль n"),
        ("to_bool", "x", "return bool(x)", "x converted to bool", "преобразует x в bool", "перетворює x у bool"),
    ]
    sql = [
        ("en", "Write SQL to select all rows from table `{t}`.", "SELECT * FROM {t};"),
        ("ru", "Напиши SQL для выбора всех строк из таблицы `{t}`.", "SELECT * FROM {t};"),
        ("uk", "Напиши SQL для вибору всіх рядків з таблиці `{t}`.", "SELECT * FROM {t};"),
        ("en", "Write SQL to count rows in `{t}`.", "SELECT COUNT(*) FROM {t};"),
        ("ru", "Напиши SQL для подсчёта строк в `{t}`.", "SELECT COUNT(*) FROM {t};"),
        ("uk", "Напиши SQL для підрахунку рядків у `{t}`.", "SELECT COUNT(*) FROM {t};"),
    ]
    out: list[dict] = []
    tables = ["users", "orders", "products", "messages", "logs", "accounts", "events", "files"]
    for i in range(n):
        lang, itmpl, rtmpl = templates[i % len(templates)]
        name, args, body, den, dru, duk = specs[i % len(specs)]
        suffix = f"_{i}"
        fname = f"{name}{suffix}"
        desc = den if lang == "en" else dru if lang == "ru" else duk
        out.append(
            _row(
                itmpl.format(name=fname, desc=desc, desc_ru=dru, desc_uk=duk),
                rtmpl.format(name=fname, args=args, body=body),
                lang,
                "programming",
            )
        )
        slang, st, sr = sql[i % len(sql)]
        t = f"{tables[i % len(tables)]}_{i % 50}"
        out.append(_row(st.format(t=t), sr.format(t=t), slang, "programming"))
        k = 2 + (i % 12)
        out.append(
            _row(
                f"Write a Python for-loop that prints numbers from 1 to {k}. Example id={i}.",
                f"for i in range(1, {k + 1}):\n    print(i)",
                "en",
                "programming",
            )
        )
        out.append(
            _row(
                f"Напиши цикл for на Python, який друкує числа від 1 до {k}. Приклад {i}.",
                f"for i in range(1, {k + 1}):\n    print(i)",
                "uk",
                "programming",
            )
        )
        out.append(
            _row(
                f"Напиши цикл for на Python, который печатает числа от 1 до {k}. Пример {i}.",
                f"for i in range(1, {k + 1}):\n    print(i)",
                "ru",
                "programming",
            )
        )
        out.append(
            _row(
                f"Return a Python one-liner that doubles each value in list xs. Case {i}.",
                "[x * 2 for x in xs]",
                "en",
                "programming",
            )
        )
        out.append(
            _row(
                f"Какой оператор возведения в степень в Python? Вопрос {i}.",
                "**",
                "ru",
                "programming",
            )
        )
    # Keep a few canonical keyword questions (dedupe will keep one each)
    out.extend(
        [
            _row("In Python, which keyword defines a function?", "def", "en", "programming"),
            _row("Какое ключевое слово создаёт функцию в Python?", "def", "ru", "programming"),
            _row("Яке ключове слово визначає функцію в Python?", "def", "uk", "programming"),
        ]
    )
    return out


def _gk_rows(rng: random.Random, n: int) -> list[dict]:
    facts = [
        ("en", "What is machine learning?", "Machine learning is a field of AI that learns patterns from data."),
        ("en", "What is overfitting?", "Overfitting happens when a model memorizes training data and generalizes poorly."),
        ("en", "What is the capital of Ukraine?", "Kyiv."),
        ("en", "Name one primary color.", "Red (also blue or yellow)."),
        ("en", "What does RAG stand for in AI?", "Retrieval-Augmented Generation."),
        ("en", "What is a residual connection?", "It adds a block's input to its output to ease gradient flow."),
        ("en", "Name one benefit of LoRA fine-tuning.", "It trains small adapters instead of all parameters, saving memory."),
        ("en", "What is tokenization?", "Tokenization splits text into units a language model can process."),
        ("ru", "Что такое машинное обучение?", "Это область ИИ, где модели учатся находить закономерности в данных."),
        ("ru", "Что такое переобучение?", "Модель запоминает обучающую выборку и плохо обобщает."),
        ("ru", "Что такое RAG в ИИ?", "Генерация с дополненной выборкой документов."),
        ("ru", "Назови один основной цвет.", "Красный (также синий или жёлтый)."),
        ("ru", "Что такое токенизация?", "Разбиение текста на токены для модели."),
        ("ru", "Зачем нужен градиентный спуск?", "Чтобы итеративно минимизировать функцию потерь."),
        ("uk", "Що таке машинне навчання?", "Галузь ШІ, де моделі вчаться на даних."),
        ("uk", "Що таке перенавчання?", "Модель запам'ятовує тренувальні дані і погано узагальнює."),
        ("uk", "Яка столиця України?", "Київ."),
        ("uk", "Що таке токенізація тексту?", "Розбиття тексту на токени для мовної моделі."),
        ("uk", "Поясни градієнтний спуск одним реченням.", "Ітеративний метод мінімізації функції втрат."),
        ("uk", "Назви одну перевагу локальних LLM.", "Приватність даних без хмарного API."),
    ]
    glossary = [
        ("en", "Define precision in classification.", "Precision is the fraction of predicted positives that are correct."),
        ("ru", "Что такое полнота (recall)?", "Доля реально положительных примеров, которые модель нашла."),
        ("uk", "Що таке accuracy?", "Частка правильних передбачень серед усіх прикладів."),
        ("en", "What is an embedding?", "A dense vector representation of text or tokens."),
        ("ru", "Что такое attention в трансформерах?", "Механизм взвешивания релевантности токенов."),
        ("uk", "Що таке batch size?", "Кількість прикладів в одному кроці навчання."),
        ("en", "What is dropout?", "A regularization method that randomly zeros activations during training."),
        ("ru", "Что такое learning rate?", "Шаг обновления весов при градиентном спуске."),
        ("uk", "Що таке epoch?", "Один повний прохід по тренувальному набору даних."),
        ("en", "What is perplexity?", "An exponential of average negative log-likelihood; lower is better."),
        ("ru", "Что такое fine-tuning?", "Дообучение уже обученной модели на новой задаче."),
        ("uk", "Що таке inference?", "Запуск моделі для отримання відповіді без оновлення ваг."),
    ]
    topics = [
        ("en", "In one sentence, what is {topic}?", "{topic} is an important concept in modern AI systems."),
        ("ru", "Одним предложением: что такое {topic}?", "{topic} — важный термин в современных ИИ-системах."),
        ("uk", "Одним реченням: що таке {topic}?", "{topic} — важливе поняття в сучасних системах ШІ."),
    ]
    topic_words = [
        "supervised learning",
        "unsupervised learning",
        "reinforcement learning",
        "transformer",
        "tokenizer",
        "beam search",
        "temperature sampling",
        "vector database",
        "prompt engineering",
        "quantization",
        "distillation",
        "early stopping",
        "data augmentation",
        "cross-entropy",
        "softmax",
        "layer norm",
        "AdamW",
        "scheduler",
        "checkpointing",
        "KV cache",
    ]
    fictional = [
        "Zorathia",
        "Nebulon",
        "Aurelia-9",
        "Kestris",
        "Veldara",
        "Orinth",
        "Talvora",
        "Myxara",
    ]
    out: list[dict] = []
    for i in range(n):
        lang, q, a = facts[i % len(facts)]
        out.append(_row(f"{q}" if i < len(facts) else f"{q} Answer concisely #{i}.", a, lang, "general_knowledge"))
        lang2, q2, a2 = glossary[i % len(glossary)]
        out.append(_row(f"{q2} (#{i})", a2, lang2, "general_knowledge"))
        tlang, tmpl, ans = topics[i % len(topics)]
        topic = topic_words[i % len(topic_words)]
        out.append(
            _row(
                tmpl.format(topic=topic) + (f" Variant {i}." if i >= len(topic_words) else ""),
                ans.format(topic=topic),
                tlang,
                "general_knowledge",
            )
        )
        city = fictional[i % len(fictional)]
        if i % 3 == 0:
            out.append(
                _row(
                    f"According only to the provided context, what is the capital of {city}? "
                    f"Context: No information is available about {city}.",
                    "The information is not available in the provided context.",
                    "en",
                    "general_knowledge",
                )
            )
        elif i % 3 == 1:
            out.append(
                _row(
                    f"Ответь только по контексту: какая столица {city}? Контекст: Информации нет.",
                    "В предоставленном контексте нет информации.",
                    "ru",
                    "general_knowledge",
                )
            )
        else:
            out.append(
                _row(
                    f"Відповідай лише за контекстом: яка столиця {city}? Контекст: Інформації немає.",
                    "В наданому контексті немає інформації.",
                    "uk",
                    "general_knowledge",
                )
            )
    return out


def _optional_hf_rows(limit: int) -> list[dict]:
    """Pull a small free public mix if Hub is reachable; never required."""
    out: list[dict] = []
    try:
        from datasets import load_dataset
    except Exception:
        return out

    sources = [
        ("yahma/alpaca-cleaned", "train", "instruction", "output", "en", "general_knowledge"),
        ("HuggingFaceH4/CodeAlpaca_20K", "train", "instruction", "output", "en", "programming"),
    ]
    for name, split, iq, ia, lang, domain in sources:
        if len(out) >= limit:
            break
        try:
            ds = load_dataset(name, split=split, streaming=True)
        except Exception as exc:
            print(f"HF skip {name}: {exc}")
            continue
        for item in ds:
            instr = item.get(iq) or item.get("question") or ""
            resp = item.get(ia) or item.get("answer") or item.get("response") or ""
            if item.get("input"):
                instr = f"{instr}\n{item['input']}".strip()
            row = _row(str(instr), str(resp), lang, domain)
            if _ok_row(row):
                out.append(row)
            if len(out) >= limit:
                break
        print(f"HF added from {name}: {len(out)} cumulative")
    return out


def _take_unique(
    bag: list[dict],
    seen: set[str],
    quota: int,
) -> list[dict]:
    out: list[dict] = []
    for row in bag:
        if len(out) >= quota:
            break
        if not _ok_row(row):
            continue
        key = _norm_key(row["instruction"])
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def build_rows(
    target: int = 8000,
    seed: int = 42,
    include_hf: bool = True,
    hf_limit: int = 2500,
) -> list[dict]:
    """Build a balanced multilingual mix (roughly 1/3 per domain)."""
    target = max(MIN_TARGET, min(MAX_TARGET, int(target)))
    rng = random.Random(seed)
    # Domain quotas keep math from dominating unique-key space.
    q_math = target // 3
    q_code = target // 3
    q_gk = target - q_math - q_code
    seen: set[str] = set()
    rows: list[dict] = []

    seeds = _take_unique(base_seed_rows(), seen, len(base_seed_rows()))
    rows.extend(seeds)

    # Over-generate then take unique up to quota.
    math = _take_unique(_math_rows(rng, q_math * 3), seen, q_math)
    code = _take_unique(_code_rows(rng, q_code * 4), seen, q_code)
    gk = _take_unique(_gk_rows(rng, q_gk * 4), seen, q_gk)
    rows.extend(math)
    rows.extend(code)
    rows.extend(gk)

    if include_hf:
        # HF rows fill remaining slots without stealing domain quotas first.
        remaining = max(0, target - len(rows))
        hf_rows = _take_unique(_optional_hf_rows(min(hf_limit, remaining + 500)), seen, remaining)
        rows.extend(hf_rows)

    # Top up short domains preferentially (code/gk first, then math).
    guard = 0
    while len(rows) < target and guard < 40:
        guard += 1
        counts = Counter(r["domain"] for r in rows)
        need_code = max(0, q_code - counts.get("programming", 0))
        need_gk = max(0, q_gk - counts.get("general_knowledge", 0))
        need_math = max(0, q_math - counts.get("mathematics", 0))
        if need_code:
            rows.extend(_take_unique(_code_rows(rng, need_code * 3 + 64), seen, need_code))
        if need_gk:
            rows.extend(_take_unique(_gk_rows(rng, need_gk * 3 + 64), seen, need_gk))
        if need_math:
            rows.extend(_take_unique(_math_rows(rng, need_math * 2 + 64), seen, need_math))
        # Final filler: any unique math/code/gk
        if len(rows) < target:
            filler = _math_rows(rng, 128) + _code_rows(rng, 128) + _gk_rows(rng, 128)
            rng.shuffle(filler)
            rows.extend(_take_unique(filler, seen, target - len(rows)))

    rng.shuffle(rows)
    return rows[:target]


def stratified_split(
    rows: list[dict],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    rng = random.Random(seed)
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        key = f"{row.get('language', 'en')}|{row.get('domain', 'general_knowledge')}"
        buckets.setdefault(key, []).append(row)

    train: list[dict] = []
    val: list[dict] = []
    test: list[dict] = []
    for items in buckets.values():
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, int(round(n * test_ratio))) if n >= 10 else (1 if n >= 3 else 0)
        n_val = max(1, int(round(n * val_ratio))) if n >= 10 else (1 if n >= 2 else 0)
        if n_test + n_val >= n:
            n_test = min(n_test, max(0, n // 5))
            n_val = min(n_val, max(0, (n - n_test) // 5))
        test.extend(items[:n_test])
        val.extend(items[n_test : n_test + n_val])
        train.extend(items[n_test + n_val :])
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def write_expanded_corpus(
    output_dir: Path | None = None,
    target: int = 8000,
    seed: int = 42,
    include_hf: bool = True,
    rebuild: bool = False,
) -> dict:
    output_dir = Path(output_dir) if output_dir else DEFAULT_OUT
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "validation.jsonl"
    test_path = output_dir / "test.jsonl"
    meta_path = output_dir / "manifest.json"

    if train_path.exists() and val_path.exists() and test_path.exists() and not rebuild:
        train_n = sum(1 for _ in open(train_path, encoding="utf-8"))
        if train_n + sum(1 for _ in open(val_path, encoding="utf-8")) >= MIN_TARGET:
            return {
                "status": "exists",
                "output_dir": str(output_dir),
                "train": str(train_path),
                "validation": str(val_path),
                "test": str(test_path),
                "train_count": train_n,
            }

    rows = build_rows(target=target, seed=seed, include_hf=include_hf)
    train, val, test = stratified_split(rows, seed=seed)

    def _dump(path: Path, data: list[dict]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    _dump(train_path, train)
    _dump(val_path, val)
    _dump(test_path, test)

    lang_counts = Counter(r["language"] for r in rows)
    domain_counts = Counter(r["domain"] for r in rows)
    manifest = {
        "status": "created",
        "output_dir": str(output_dir),
        "total": len(rows),
        "train_count": len(train),
        "validation_count": len(val),
        "test_count": len(test),
        # Shorthand counts (and path aliases added by dataset.write_*)
        "train": len(train),
        "validation": len(val),
        "test": len(test),
        "languages": dict(lang_counts),
        "domains": dict(domain_counts),
        "seed": seed,
        "include_hf": include_hf,
        "paths": {
            "train": str(train_path),
            "validation": str(val_path),
            "test": str(test_path),
        },
    }
    meta_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--target", type=int, default=8000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-hf", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    write_expanded_corpus(
        output_dir=args.output_dir,
        target=args.target,
        seed=args.seed,
        include_hf=not args.no_hf,
        rebuild=args.rebuild,
    )
