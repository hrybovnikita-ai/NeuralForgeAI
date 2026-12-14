import hashlib
from ai_engine.training_recovery.compatibility import (
    TrainingCompatibilityValidator,
)


def test_validator_version():
    validator = TrainingCompatibilityValidator()
    assert validator.VERSION == "1.0.0"


def test_create_report():
    validator = TrainingCompatibilityValidator()
    report = validator.create_report("test")

    assert report["model"] == "test"
    assert report["mode"] == "read_only"
    assert report["training_started"] is False
    assert report["checkpoints_modified"] is False


def test_successful_check():
    validator = TrainingCompatibilityValidator()
    report = validator.create_report("test")

    validator.check(report, "example", True)

    assert report["checks"]["example"]["passed"]
    assert report["errors"] == []


def test_failed_check():
    validator = TrainingCompatibilityValidator()
    report = validator.create_report("test")

    validator.check(report, "example", False)

    assert not report["checks"]["example"]["passed"]
    assert "example" in report["errors"]


def test_finalize_success():
    validator = TrainingCompatibilityValidator()
    report = validator.create_report("test")

    validator.check(report, "example", True)

    result = validator.finalize(report)

    assert result["passed"] is True
    assert result["status"] == "passed"


def test_finalize_failure():
    validator = TrainingCompatibilityValidator()
    report = validator.create_report("test")

    validator.check(report, "example", False)

    result = validator.finalize(report)

    assert result["passed"] is False
    assert result["status"] == "failed"


def test_sha256(tmp_path):
    path = tmp_path / "test.txt"
    path.write_bytes(b"NeuralForgeAI")

    expected = hashlib.sha256(
        b"NeuralForgeAI"
    ).hexdigest()

    assert (
        TrainingCompatibilityValidator.sha256(path)
        == expected
    )
