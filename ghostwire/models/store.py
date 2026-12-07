"""On-disk model store: one directory per detector plus a manifest each."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ghostwire.models.autoencoder import AutoencoderDetector
from ghostwire.models.base import Detector, ThresholdBundle
from ghostwire.models.ensemble import EnsembleDetector
from ghostwire.models.isolation_forest import IsolationForestDetector
from ghostwire.models.lgbm import LGBMDetector
from ghostwire.models.mlp import MLPDetector
from ghostwire.models.registry import ManifestError, ModelManifest, save_manifest
from ghostwire.paths import project_path

MODEL_NAMES: tuple[str, ...] = ("lgbm", "mlp", "autoencoder", "isolation_forest", "ensemble")
THRESHOLDS_FILE = "thresholds.json"

_INDEPENDENT = {"lgbm", "mlp", "autoencoder", "isolation_forest"}


def store_root(models_dir: str | Path | None = None) -> Path:
    """Resolve the model store directory."""
    if models_dir is None:
        return project_path("models_store")
    return Path(models_dir)


def model_dir(name: str, models_dir: str | Path | None = None) -> Path:
    """Directory for one detector."""
    return store_root(models_dir) / name


def load_detector(name: str, models_dir: str | Path | None = None) -> Detector:
    """Load a single detector, using its manifest to find the artifact."""
    root = store_root(models_dir)
    directory = model_dir(name, models_dir)
    manifest = ModelManifest.read(directory)
    manifest.verify_artifact(root)
    artifact = root / manifest.artifact
    if name == "lgbm":
        return LGBMDetector.load(artifact.parent, artifact.name)
    if name == "mlp":
        return MLPDetector.load(artifact.parent, artifact.name)
    if name == "autoencoder":
        return AutoencoderDetector.load(artifact.parent, artifact.name)
    if name == "isolation_forest":
        return IsolationForestDetector.load(artifact.parent, artifact.name)
    if name == "ensemble":
        members = {member: load_detector(member, models_dir) for member in _INDEPENDENT}
        return EnsembleDetector.load(directory, members, artifact.name)
    raise ManifestError(f"unknown model {name!r}")


def load_all(models_dir: str | Path | None = None) -> dict[str, Detector]:
    """Load every detector that has a complete manifest."""
    loaded: dict[str, Detector] = {}
    for name in MODEL_NAMES:
        if (model_dir(name, models_dir) / "manifest.json").exists():
            loaded[name] = load_detector(name, models_dir)
    if not loaded:
        raise FileNotFoundError(
            f"no trained models in {store_root(models_dir)}; run `make train` first"
        )
    return loaded


def save_detector(
    detector: Detector,
    name: str,
    *,
    config: dict[str, Any],
    data: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    models_dir: str | Path | None = None,
) -> ModelManifest:
    """Persist a detector artifact and write its provenance manifest."""
    directory = model_dir(name, models_dir)
    directory.mkdir(parents=True, exist_ok=True)
    artifact = detector.save(directory)
    return save_manifest(
        directory,
        root=store_root(models_dir),
        name=name,
        artifact_filename=artifact,
        config=config,
        data=data,
        metrics=metrics or {},
        extra=extra or {name: detector.as_dict()},
    )


def manifest(name: str, models_dir: str | Path | None = None) -> ModelManifest:
    """Read one manifest."""
    return ModelManifest.read(model_dir(name, models_dir))


def load_thresholds(models_dir: str | Path | None = None) -> ThresholdBundle:
    """Load the frozen thresholds written by the evaluation step."""
    return ThresholdBundle.load(store_root(models_dir) / THRESHOLDS_FILE)


def save_thresholds(bundle: ThresholdBundle, models_dir: str | Path | None = None) -> Path:
    """Persist frozen thresholds."""
    target = store_root(models_dir) / THRESHOLDS_FILE
    bundle.save(target)
    return target
