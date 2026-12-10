from __future__ import annotations

from http.client import HTTPException
import os
import tarfile
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from uuid import uuid4

from filelock import FileLock, Timeout
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity, download_url, extract_archive


class CIFAR10CacheError(RuntimeError):
    pass


def _dataset_is_valid(root: Path) -> bool:
    data_dir = root / CIFAR10.base_folder
    expected_files = (*CIFAR10.train_list, *CIFAR10.test_list)
    return bool(expected_files) and all(
        check_integrity(str(data_dir / filename), md5)
        for filename, md5 in expected_files
    )


def _publish_dataset(staging_root: Path, dataset_root: Path) -> None:
    staged_data = staging_root / CIFAR10.base_folder
    if not _dataset_is_valid(staging_root):
        raise CIFAR10CacheError(
            "Extracted CIFAR-10 files failed their checksum verification."
        )

    destination = dataset_root / CIFAR10.base_folder
    backup: Path | None = None
    if destination.exists():
        backup = dataset_root / f".{CIFAR10.base_folder}.invalid-{uuid4().hex}"
        os.replace(destination, backup)

    try:
        os.replace(staged_data, destination)
    except OSError:
        if backup is not None and backup.exists() and not destination.exists():
            os.replace(backup, destination)
        raise


def _extract_verified_archive(archive: Path, dataset_root: Path) -> None:
    with TemporaryDirectory(
        prefix=".cifar10-extract-", dir=str(dataset_root)
    ) as staging_dir:
        staging_root = Path(staging_dir)
        extract_archive(str(archive), str(staging_root))
        _publish_dataset(staging_root, dataset_root)


def _download_and_extract(dataset_root: Path, retries: int, retry_delay: float) -> None:
    last_error: Exception | None = None
    retryable_errors = (
        OSError,
        EOFError,
        HTTPException,
        RuntimeError,
        tarfile.TarError,
        URLError,
    )

    for attempt in range(retries):
        try:
            with TemporaryDirectory(
                prefix=".cifar10-download-", dir=str(dataset_root)
            ) as download_dir:
                download_path = Path(download_dir)
                archive = download_path / CIFAR10.filename
                download_url(
                    CIFAR10.url,
                    str(download_path),
                    filename=CIFAR10.filename,
                    md5=CIFAR10.tgz_md5,
                )
                if not check_integrity(str(archive), CIFAR10.tgz_md5):
                    raise CIFAR10CacheError(
                        "Downloaded CIFAR-10 archive failed its MD5 checksum."
                    )
                _extract_verified_archive(archive, dataset_root)
            return
        except retryable_errors as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(retry_delay * (2**attempt))

    raise CIFAR10CacheError(
        f"Unable to download and verify CIFAR-10 after {retries} attempts."
    ) from last_error


def ensure_cifar10_dataset(
    dataset_root: Path,
    *,
    retries: int = 3,
    retry_delay: float = 1.0,
    lock_timeout: float = 600.0,
) -> Path:
    if retries < 1:
        raise ValueError("retries must be at least one.")
    if retry_delay < 0:
        raise ValueError("retry_delay cannot be negative.")
    if lock_timeout < 0:
        raise ValueError("lock_timeout cannot be negative.")

    root = Path(dataset_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(root / ".cifar10-cache.lock"), timeout=lock_timeout)
    try:
        with lock:
            if _dataset_is_valid(root):
                return root

            archive = root / CIFAR10.filename
            if archive.is_file() and check_integrity(str(archive), CIFAR10.tgz_md5):
                try:
                    _extract_verified_archive(archive, root)
                except (OSError, EOFError, RuntimeError, tarfile.TarError) as error:
                    raise CIFAR10CacheError(
                        f"Could not extract the verified CIFAR-10 archive: {archive}"
                    ) from error
                return root

            _download_and_extract(root, retries, retry_delay)
            if not _dataset_is_valid(root):
                raise CIFAR10CacheError(
                    "CIFAR-10 cache failed verification after extraction."
                )
            return root
    except Timeout as error:
        raise CIFAR10CacheError(
            f"Timed out waiting for the shared CIFAR-10 cache lock at {root}."
        ) from error
