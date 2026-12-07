"""Kaggle acquisition of the PaySim dataset.

Credentials (see docs/DATA.md):

* Create https://www.kaggle.com/settings/api and download ``kaggle.json``.
* Put it at ``%USERPROFILE%/.kaggle/kaggle.json`` (Windows) or
  ``~/.kaggle/kaggle.json`` (POSIX), **or** set ``KAGGLE_USERNAME`` and
  ``KAGGLE_KEY`` in the environment.

Nothing here is executed automatically: ``make data`` is an explicit step, and the
download is ~470 MB.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

from ghostwire.config import load_config
from ghostwire.data.load import read_paysim
from ghostwire.paths import ensure_dir, project_path

DOWNLOAD_URL_TEMPLATE = "https://www.kaggle.com/api/v1/datasets/download/{ref}"


class CredentialsMissing(RuntimeError):
    """Raised when no Kaggle API credentials can be found."""


def kaggle_credentials_present() -> bool:
    """True when kaggle.json or the KAGGLE_* environment variables exist."""
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    home = Path.home()
    return (home / ".kaggle" / "kaggle.json").exists() or (home / ".config" / "kaggle" / "kaggle.json").exists()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Streaming sha256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def download_dataset(cfg: dict[str, Any], *, force: bool = False) -> Path:
    """Download and unpack PaySim, returning the CSV path."""
    dataset = cfg["dataset"]
    raw_path = project_path(cfg["paths"]["raw_csv"])
    if raw_path.exists() and not force:
        _write_provenance(raw_path, dataset)
        return raw_path
    if not kaggle_credentials_present():
        raise CredentialsMissing(
            "No Kaggle credentials found. Create a token at "
            "https://www.kaggle.com/settings/api and save it as "
            "~/.kaggle/kaggle.json, or export KAGGLE_USERNAME / KAGGLE_KEY. "
            "See docs/DATA.md."
        )

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    download_dir = ensure_dir(project_path("data/raw/_download"))
    print(f"downloading {dataset['kaggle_ref']} (~470 MB) ...")
    api.dataset_download_files(dataset["kaggle_ref"], path=str(download_dir), unzip=False)

    archives = sorted(download_dir.glob("*.zip"))
    if not archives:
        raise RuntimeError(f"no archive downloaded into {download_dir}")
    with zipfile.ZipFile(archives[0]) as archive:
        archive.extractall(download_dir)

    candidates = sorted(download_dir.glob("*.csv"))
    if not candidates:
        raise RuntimeError(f"no CSV found after unpacking {archives[0]}")
    chosen = next(
        (c for c in candidates if c.name == dataset["csv_filename"]),
        max(candidates, key=lambda p: p.stat().st_size),
    )
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(chosen), raw_path)
    _write_provenance(raw_path, dataset)
    return raw_path


def verify_dataset(cfg: dict[str, Any], *, strict_rows: bool = False) -> dict[str, Any]:
    """Load the dataset and report shape, label rate and checksum."""
    raw_path = project_path(cfg["paths"]["raw_csv"])
    frame = read_paysim(raw_path)
    expected = int(cfg["dataset"].get("expected_rows", 0))
    report = {
        "path": str(raw_path),
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "fraud_rows": int(frame["isFraud"].sum()),
        "fraud_rate": float(frame["isFraud"].mean()),
        "step_min": int(frame["step"].min()),
        "step_max": int(frame["step"].max()),
        "sha256": sha256_file(raw_path),
        "expected_rows": expected,
    }
    if expected and len(frame) != expected:
        message = f"row count {len(frame)} != expected {expected}"
        if strict_rows:
            raise RuntimeError(message)
        print(f"warning: {message}", file=sys.stderr)
    return report


def _write_provenance(raw_path: Path, dataset: dict[str, Any]) -> None:
    """Record where the raw file came from next to it."""
    target = raw_path.parent / "SOURCE.txt"
    lines = [
        f"dataset: {dataset['name']}",
        f"kaggle: {dataset['kaggle_ref']}",
        f"file: {raw_path.name}",
        f"sha256: {sha256_file(raw_path)}",
        f"bytes: {raw_path.stat().st_size}",
        "license: see the Kaggle dataset page (CC BY-SA 4.0 at time of writing)",
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``make data``."""
    parser = argparse.ArgumentParser(description="Download and verify the PaySim dataset.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--strict-rows", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if not args.verify_only:
        path = download_dataset(cfg, force=args.force)
        print(f"dataset ready at {path}")
    report = verify_dataset(cfg, strict_rows=args.strict_rows)
    for key, value in report.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
