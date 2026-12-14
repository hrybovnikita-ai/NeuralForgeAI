from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkCase:
    id: str
    query: str
    language: str
    relevant: tuple[str, ...]


BENCHMARK_CASES = [
    BenchmarkCase(
        "en_01",
        "What is NeuralForge AI?",
        "en",
        ("neuralforge_overview.txt",),
    ),
    BenchmarkCase(
        "en_02",
        "How does Qwen LoRA fine-tuning work?",
        "en",
        ("qwen_lora.txt",),
    ),
    BenchmarkCase(
        "en_03",
        "What architecture does NeuralForge LLM v3 use?",
        "en",
        ("llm_v3.txt",),
    ),
    BenchmarkCase(
        "ru_01",
        "Что такое NeuralForge AI?",
        "ru",
        ("neuralforge_overview.txt",),
    ),
    BenchmarkCase(
        "ru_02",
        "Как обучается модель Qwen с помощью LoRA?",
        "ru",
        ("qwen_lora.txt",),
    ),
    BenchmarkCase(
        "ru_03",
        "Какая архитектура используется в LLM v3?",
        "ru",
        ("llm_v3.txt",),
    ),
    BenchmarkCase(
        "uk_01",
        "Що таке NeuralForge AI?",
        "uk",
        ("neuralforge_overview.txt",),
    ),
    BenchmarkCase(
        "uk_02",
        "Як працює навчання Qwen за допомогою LoRA?",
        "uk",
        ("qwen_lora.txt",),
    ),
    BenchmarkCase(
        "uk_03",
        "Яку архітектуру використовує NeuralForge LLM v3?",
        "uk",
        ("llm_v3.txt",),
    ),
]


def load_benchmark():
    return list(BENCHMARK_CASES)
