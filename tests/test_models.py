"""Model determinism, manifest integrity and threshold handling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ghostwire.models.base import ThresholdBundle
from ghostwire.models.registry import ManifestError, ModelManifest
from ghostwire.models.store import load_all, load_thresholds


def test_deterministic_scoring(tiny_store, prepared) -> None:
    models_dir, _ = tiny_store
    detectors = load_all(models_dir)
    X = prepared.X("test")[:128]
    for name, detector in detectors.items():
        first = detector.score(X)
        second = detector.score(X)
        np.testing.assert_array_equal(first, second, err_msg=f"{name} is not deterministic")


def test_reload_reproduces_scores(tiny_store, prepared) -> None:
    models_dir, _ = tiny_store
    X = prepared.X("test")[:256]
    first = {name: det.score(X) for name, det in load_all(models_dir).items()}
    second = {name: det.score(X) for name, det in load_all(models_dir).items()}
    for name in first:
        np.testing.assert_allclose(first[name], second[name], rtol=0, atol=0)


def test_manifest_hash_matches_artifact(tiny_store) -> None:
    models_dir, _ = tiny_store
    manifests = {name: ModelManifest.read(models_dir / name) for name in
                 ("lgbm", "mlp", "autoencoder", "isolation_forest", "ensemble")}
    for name, manifest in manifests.items():
        assert manifest.verify_artifact(models_dir), name
        assert len(manifest.artifact_sha256) == 64
        assert manifest.git_commit


def test_tampered_artifact_is_detected(tiny_store, tmp_path) -> None:
    import shutil

    models_dir, _ = tiny_store
    copied = tmp_path / "copy"
    shutil.copytree(models_dir, copied)
    artifact = next((copied / "lgbm").glob("model.*"))
    artifact.write_bytes(artifact.read_bytes() + b"tampered")
    manifest = ModelManifest.read(copied / "lgbm")
    with pytest.raises(ManifestError):
        manifest.verify_artifact(copied)


def test_manifest_records_provenance(tiny_store) -> None:
    models_dir, _ = tiny_store
    payload = json.loads((models_dir / "lgbm" / "manifest.json").read_text("utf-8"))
    for key in ("config", "data", "metrics", "artifact_sha256", "git_commit", "created_at"):
        assert key in payload
    assert payload["data"]["synthetic"] is True


def test_threshold_bundle_roundtrip(tmp_path, tiny_store) -> None:
    _, _ = tiny_store
    bundle = ThresholdBundle({"lgbm": 0.42}, {"fit_split": "val"})
    path = tmp_path / "thresholds.json"
    bundle.save(path)
    loaded = ThresholdBundle.load(path)
    assert loaded["lgbm"] == pytest.approx(0.42)
    assert loaded.metadata["fit_split"] == "val"


def test_frozen_thresholds_exist_after_eval(tiny_store) -> None:
    models_dir, results_dir = tiny_store
    bundle = load_thresholds(models_dir)
    baseline = json.loads((Path(results_dir) / "baseline_metrics.json").read_text("utf-8"))
    assert baseline["threshold_fit_split"] == "val"
    for name, value in baseline["frozen_thresholds"].items():
        assert bundle[name] == pytest.approx(value)
