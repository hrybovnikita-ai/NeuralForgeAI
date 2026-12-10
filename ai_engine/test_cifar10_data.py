from __future__ import annotations

import hashlib
import tarfile
from io import BytesIO
from pathlib import Path

import pytest

from ai_engine import cifar10_data


def make_archive(payload: bytes) -> bytes:
    output = BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        entry = tarfile.TarInfo("cifar-10-batches-py/train_batch")
        entry.size = len(payload)
        archive.addfile(entry, BytesIO(payload))
    return output.getvalue()


def configure_archive(
    monkeypatch: pytest.MonkeyPatch, payload: bytes
) -> tuple[bytes, str]:
    archive = make_archive(payload)
    monkeypatch.setattr(cifar10_data.CIFAR10, "base_folder", "cifar-10-batches-py")
    monkeypatch.setattr(
        cifar10_data.CIFAR10,
        "train_list",
        [("train_batch", hashlib.md5(payload).hexdigest())],
    )
    monkeypatch.setattr(cifar10_data.CIFAR10, "test_list", [])
    monkeypatch.setattr(cifar10_data.CIFAR10, "filename", "cifar-10-python.tar.gz")
    monkeypatch.setattr(
        cifar10_data.CIFAR10, "tgz_md5", hashlib.md5(archive).hexdigest()
    )
    monkeypatch.setattr(cifar10_data.CIFAR10, "url", "https://example.invalid/cifar")
    return archive, hashlib.md5(archive).hexdigest()


def test_retries_bad_download_then_verifies_and_caches_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"valid CIFAR batch content"
    archive, expected_md5 = configure_archive(monkeypatch, payload)
    attempts = 0

    def fake_download(
        url: str, root: str, filename: str, md5: str
    ) -> None:
        nonlocal attempts
        assert url == "https://example.invalid/cifar"
        assert md5 == expected_md5
        attempts += 1
        downloaded = b"truncated archive" if attempts == 1 else archive
        (Path(root) / filename).write_bytes(downloaded)

    monkeypatch.setattr(cifar10_data, "download_url", fake_download)

    result = cifar10_data.ensure_cifar10_dataset(
        tmp_path, retries=2, retry_delay=0
    )

    assert result == tmp_path.resolve()
    assert attempts == 2
    assert (tmp_path / "cifar-10-batches-py" / "train_batch").read_bytes() == payload


def test_verified_cache_is_shared_without_redownloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"cached CIFAR batch"
    configure_archive(monkeypatch, payload)
    data_dir = tmp_path / "cifar-10-batches-py"
    data_dir.mkdir()
    (data_dir / "train_batch").write_bytes(payload)

    def unexpected_download(*args: object, **kwargs: object) -> None:
        pytest.fail("A valid shared dataset cache should not download again.")

    monkeypatch.setattr(cifar10_data, "download_url", unexpected_download)

    assert cifar10_data.ensure_cifar10_dataset(tmp_path) == tmp_path.resolve()
    assert cifar10_data.ensure_cifar10_dataset(tmp_path) == tmp_path.resolve()


def test_reuses_existing_archive_only_after_checksum_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"archive-backed CIFAR batch"
    archive, _ = configure_archive(monkeypatch, payload)
    archive_path = tmp_path / "cifar-10-python.tar.gz"
    archive_path.write_bytes(archive)

    def unexpected_download(*args: object, **kwargs: object) -> None:
        pytest.fail("The verified local archive should be reused.")

    monkeypatch.setattr(cifar10_data, "download_url", unexpected_download)

    cifar10_data.ensure_cifar10_dataset(tmp_path)

    assert (tmp_path / "cifar-10-batches-py" / "train_batch").read_bytes() == payload
    assert archive_path.read_bytes() == archive


def test_retry_exhaustion_preserves_corrupted_cached_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_archive(monkeypatch, b"valid batch")
    archive_path = tmp_path / "cifar-10-python.tar.gz"
    archive_path.write_bytes(b"existing corrupted archive")
    attempts = 0

    def fake_download(
        url: str, root: str, filename: str, md5: str
    ) -> None:
        nonlocal attempts
        attempts += 1
        (Path(root) / filename).write_bytes(b"bad download")

    monkeypatch.setattr(cifar10_data, "download_url", fake_download)

    with pytest.raises(cifar10_data.CIFAR10CacheError, match="after 2 attempts"):
        cifar10_data.ensure_cifar10_dataset(
            tmp_path, retries=2, retry_delay=0
        )

    assert attempts == 2
    assert archive_path.read_bytes() == b"existing corrupted archive"
