"""NeuralForgeAI engine package.

``MLEngine`` remains the legacy public export when its optional dependencies
(e.g. MLflow) are installed. Subpackages such as ``ai_engine.llm_v3`` must stay
importable even when those extras are absent.
"""

try:
    from ai_engine.service import MLEngine

    __all__ = ["MLEngine"]
except ImportError:  # pragma: no cover - optional legacy dependency path
    MLEngine = None  # type: ignore[misc, assignment]
    __all__: list[str] = []
