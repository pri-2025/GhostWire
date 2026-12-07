"""Model artifacts and provenance manifests.

Each saved model is a directory in ``models_store/``::

    lgbm/
      manifest.json
      model.lgbm

The manifest pins the artifact bytes (sha256), the git commit it was produced
from, the resolved config, the fingerprint of the training data and the metrics
observed at training time. The API re-hashes the artifact on load and reports the
hash in ``GET /v1/health``, so a swapped or stale artifact is visible.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ghostwire.paths import project_path

MANIFEST_NAME = "manifest.json"


class ManifestError(ValueError):
    """Raised when a manifest is missing, malformed or does not match its artifact."""


def sha256_path(path: str | Path, chunk: int = 1 << 20) -> str:
    """Streaming sha256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(payload: Any) -> str:
    """Stable hash of a JSON-serialisable object."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def git_commit() -> str:
    """Current commit (``unknown`` outside a repo / shallow CI checkouts)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_path()),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return out.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def git_dirty() -> bool:
    """True when the working tree has uncommitted changes."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(project_path()),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return bool(out.stdout.strip())
    except (subprocess.SubprocessError, OSError):
        return False


@dataclass
class ModelManifest:
    """Provenance record for one saved detector."""

    name: str
    version: str
    artifact: str
    artifact_sha256: str
    artifact_bytes: int
    config: dict[str, Any] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    git_commit: str = field(default_factory=git_commit)
    git_dirty: bool = field(default_factory=git_dirty)
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    python: str = field(default_factory=lambda: platform.python_version())
    platform: str = field(default_factory=lambda: platform.platform())
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable manifest body."""
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "version": self.version,
            "artifact": self.artifact,
            "artifact_sha256": self.artifact_sha256,
            "artifact_bytes": self.artifact_bytes,
            "config": self.config,
            "data": self.data,
            "metrics": self.metrics,
            "extra": self.extra,
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "created_at": self.created_at,
            "python": self.python,
            "platform": self.platform,
        }

    def write(self, directory: str | Path) -> Path:
        """Write ``manifest.json`` into ``directory``."""
        target = Path(directory) / MANIFEST_NAME
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=False), "utf-8")
        return target

    @classmethod
    def read(cls, directory: str | Path) -> ModelManifest:
        """Load and validate the manifest in ``directory``."""
        path = Path(directory) / MANIFEST_NAME
        if not path.exists():
            raise ManifestError(f"no manifest at {path}")
        payload = json.loads(path.read_text("utf-8"))
        known = {f for f in cls.__dataclass_fields__ if f != "schema_version"}
        missing = {"name", "artifact", "artifact_sha256"} - set(payload)
        if missing:
            raise ManifestError(f"manifest {path} missing fields: {sorted(missing)}")
        return cls(**{k: v for k, v in payload.items() if k in known})

    def verify_artifact(self, base_dir: str | Path | None = None) -> bool:
        """Re-hash the artifact and compare it with the manifest."""
        base = Path(base_dir) if base_dir else project_path("models_store")
        artifact_path = base / self.artifact
        if not artifact_path.exists():
            raise ManifestError(f"artifact missing: {artifact_path}")
        digest = sha256_path(artifact_path)
        if digest != self.artifact_sha256:
            raise ManifestError(
                f"artifact hash mismatch for {self.name}: {digest} != {self.artifact_sha256}"
            )
        return True


def save_manifest(
    directory: str | Path,
    *,
    name: str,
    artifact_filename: str,
    config: dict[str, Any],
    data: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    version: str = "0.1.0",
    root: str | Path | None = None,
) -> ModelManifest:
    """Hash the artifact in ``directory`` and write its manifest.

    ``artifact`` is stored relative to the model store root (``root``), so the
    manifest stays valid when the store is moved or copied somewhere else.
    """
    base = Path(directory)
    artifact_path = base / artifact_filename
    if not artifact_path.exists():
        raise ManifestError(f"artifact {artifact_path} was not written")
    if root is not None:
        relative = artifact_path.relative_to(Path(root))
    else:
        relative = Path(artifact_filename)
    manifest = ModelManifest(
        name=name,
        version=version,
        artifact=str(relative).replace("\\", "/"),
        artifact_sha256=sha256_path(artifact_path),
        artifact_bytes=artifact_path.stat().st_size,
        config=config,
        data=data,
        metrics=metrics or {},
        extra=extra or {},
    )
    manifest.write(base)
    return manifest


def environment() -> dict[str, Any]:
    """Runtime fingerprint written into every manifest."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
