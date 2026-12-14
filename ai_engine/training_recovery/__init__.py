"""NeuralForge AI Training Recovery Engine."""

from importlib import import_module


__version__ = "1.0.0"

_EXPORTS = {
    "CheckpointInfo": "checkpoint_manager",
    "CheckpointManager": "checkpoint_manager",
    "ValidationResult": "validator",
    "CheckpointValidator": "validator",
    "RecoveryPlan": "recovery",
    "TrainingRecovery": "recovery",
    "SessionManager": "session_manager",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)

    module = import_module(
        f".{_EXPORTS[name]}",
        __name__,
    )

    value = getattr(module, name)
    globals()[name] = value
    return value
