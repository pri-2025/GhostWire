"""Live attack lab: craft PGD / HopSkipJump evasions and score them with defences off/on.

Defences OFF: weighted ensemble score compared with the frozen ensemble threshold.
Defences ON: query monitor (a probing identity blocks the transaction) plus
any-member fusion (any detector at or above its own frozen threshold flags).

The lab runs against the same scoring service the API uses. It never modifies
stored data or the live query monitor.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch

from ghostwire.attacks.blackbox import hopskipjump
from ghostwire.attacks.constraints import ThreatModel
from ghostwire.attacks.gradient import build_loss, pgd
from ghostwire.attacks.space import AttackSpace
from ghostwire.config import load_config
from ghostwire.defences.query_monitor import QueryMonitor, QueryMonitorConfig
from ghostwire.features.differentiable import HistoryConstants, feature_matrix_from_raw_batch
from ghostwire.features.registry import FEATURE_ORDER
from ghostwire.models.preprocessing import Standardizer
from ghostwire.paths import project_path

if TYPE_CHECKING:
    from ghostwire.api.service import ScoringService

SAMPLE_COLUMNS: tuple[str, ...] = (
    "txn_id",
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
)
DEFAULT_CONSTANTS: dict[str, float] = {
    "prior_count": 0.0,
    "log_prior_amount_sum": 0.0,
    "log_prior_amount_mean": 0.0,
    "prior_count_24h": 0.0,
    "log_prior_amount_24h": 0.0,
    "last_prior_step": -1.0,
    "is_new_account": 1.0,
}
FUSION_MEMBERS: tuple[str, ...] = ("lgbm", "mlp", "autoencoder", "isolation_forest")


def resolve_path(value: str | Path) -> Path:
    """Resolve a possibly-relative project path."""
    path = Path(value)
    return path if path.is_absolute() else project_path(path)


def _scalar(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def build_attack_samples(prepared: Any, n: int = 80) -> dict[str, Any]:
    """Deterministically pick test-split fraud rows and their history constants.

    For every selected row the history constants are captured for the original step
    and the ``+-2`` shift window allowed by the threat model, so the lab can
    re-extract features for crafted records without loading the full history store.
    """
    frame = prepared.raw_split("test")
    fraud = frame.loc[frame["isFraud"] == 1].sort_values("txn_id")
    if fraud.empty:
        raise RuntimeError("no fraud rows in the test split")
    if len(fraud) > n:
        index = np.linspace(0, len(fraud) - 1, num=n).round().astype(int)
        fraud = fraud.iloc[np.unique(index)]
    rows: list[dict[str, Any]] = []
    constants: dict[str, dict[str, float]] = {}
    for record in fraud.loc[:, list(SAMPLE_COLUMNS)].to_dict("records"):
        clean = {column: _scalar(record[column]) for column in SAMPLE_COLUMNS}
        clean["txn_id"] = int(clean["txn_id"])
        clean["step"] = int(clean["step"])
        clean["type"] = str(clean["type"])
        clean["nameOrig"] = str(clean["nameOrig"])
        clean["nameDest"] = str(clean["nameDest"])
        clean["isFraud"] = int(clean["isFraud"])
        rows.append(clean)
        account = clean["nameOrig"]
        base_step = int(clean["step"])
        for step in range(base_step - 2, base_step + 3):
            key = f"{account}|{step}"
            if key not in constants:
                values = prepared.history.constants(account, step)
                constants[key] = {name: float(_scalar(value)) for name, value in values.items()}
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_rows": len(rows),
        "rows": rows,
        "constants": constants,
    }


class AttackLab:
    """Runs bounded PGD / HopSkipJump experiments against the loaded scoring service."""

    def __init__(
        self,
        service: ScoringService,
        *,
        samples_path: str | Path = "data/processed/attack_lab_samples.json",
        threat_config_path: str | Path = "configs/threat_model.yaml",
        data_config_path: str | Path = "configs/data.yaml",
        defence_config_path: str | Path = "configs/defence.yaml",
        max_samples: int = 100,
    ) -> None:
        self.service = service
        self.samples_path = resolve_path(samples_path)
        self.threat_config_path = threat_config_path
        self.data_config_path = data_config_path
        self.defence_config_path = defence_config_path
        self.max_samples = int(max_samples)
        self.threat_cfg = load_config(str(threat_config_path))
        self.data_cfg = load_config(str(data_config_path))
        defence_cfg = load_config(str(defence_config_path))
        self.monitor_config = QueryMonitorConfig.from_config(defence_cfg["query_monitor"])
        self.window = int(self.data_cfg["features"]["velocity_window_steps"])
        self.seed = int(self.data_cfg.get("seed", 1337))
        self._lock = threading.Lock()
        self._artifact: dict[str, Any] | None = None

    # ------------------------------------------------------------------ samples
    def availability(self) -> dict[str, Any]:
        """Whether the lab can run without building samples first."""
        artifact_exists = self.samples_path.exists()
        processed = project_path("data/processed/features_paysim.parquet").exists()
        return {
            "ready": artifact_exists or processed,
            "samples_path": str(self.samples_path),
            "samples_artifact_exists": artifact_exists,
            "prepared_data_exists": processed,
        }

    def _load_artifact(self) -> dict[str, Any]:
        with self._lock:
            if self._artifact is not None:
                return self._artifact
            if self.samples_path.exists():
                data = json.loads(self.samples_path.read_text(encoding="utf-8"))
            else:
                from ghostwire.experiment import load_prepared

                prepared = load_prepared(self.data_cfg, synthetic=False)
                data = build_attack_samples(prepared)
                self.samples_path.parent.mkdir(parents=True, exist_ok=True)
                self.samples_path.write_text(
                    json.dumps(data, separators=(",", ":")), encoding="utf-8"
                )
            self._artifact = data
            return data

    # ------------------------------------------------------------------ scoring
    def _scaler(self) -> Standardizer:
        scaler = getattr(self.service.detectors.get("mlp"), "scaler", None)
        if isinstance(scaler, Standardizer):
            return scaler
        dim = len(FEATURE_ORDER)
        return Standardizer(mean=np.zeros(dim), std=np.ones(dim))

    def _constants_for(self, record: dict[str, Any], constants: dict[str, Any]) -> dict[str, float]:
        key = f"{record['nameOrig']}|{int(round(float(record['step'])))}"
        value = constants.get(key)
        return value if value is not None else dict(DEFAULT_CONSTANTS)

    def _extract(self, records: list[dict[str, Any]], constants: dict[str, Any]) -> np.ndarray:
        batch_constants = [self._constants_for(record, constants) for record in records]
        matrix = feature_matrix_from_raw_batch(records, batch_constants, window=self.window)
        return np.asarray(matrix, dtype=np.float32)

    def _off_and_fusion(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        thresholds = self.service.thresholds.thresholds
        ensemble = self.service.detectors["ensemble"]
        off_flag = ensemble.score(features) >= float(thresholds["ensemble"])
        fusion_flag = np.zeros(features.shape[0], dtype=bool)
        for name in FUSION_MEMBERS:
            detector = self.service.detectors.get(name)
            if detector is not None and name in thresholds:
                fusion_flag |= detector.score(features) >= float(thresholds[name])
        return off_flag, fusion_flag

    @staticmethod
    def _summary(
        flagged: np.ndarray, detected_before: np.ndarray, monitor_flagged: np.ndarray | None = None
    ) -> dict[str, Any]:
        denom = int(detected_before.sum())
        evasions_mask = (~flagged) & detected_before
        evasions = int(evasions_mask.sum())
        return {
            "detected_before": denom,
            "evasions": evasions,
            "asr_detected": float(evasions / denom) if denom else float("nan"),
            "monitor_flagged_samples": (
                int(monitor_flagged.sum()) if monitor_flagged is not None else 0
            ),
        }

    # -------------------------------------------------------------------- run
    def run(
        self,
        *,
        attack_type: str = "hsj",
        samples: int = 15,
        budgets: list[int] | None = None,
        epsilons: list[float] | None = None,
        workers: int = 4,
    ) -> dict[str, Any]:
        """Run one attack experiment and return ASR off/on plus a curve."""
        started = time.perf_counter()
        if attack_type not in ("pgd", "hsj"):
            raise ValueError("attack_type must be 'pgd' or 'hsj'")
        data = self._load_artifact()
        rows_all = data["rows"]
        if not rows_all:
            raise RuntimeError("attack sample file has no rows")
        n = min(max(1, int(samples)), self.max_samples, len(rows_all))
        rows = rows_all[:n]
        constants = data["constants"]
        frame = pd.DataFrame(rows)
        tm = ThreatModel.from_config(self.threat_cfg, seed=self.seed)
        space = AttackSpace(frame, tm)
        originals = space.originals()
        u_origin = space.encode_origin()
        base_features = self._extract(originals, constants)
        detected_before, _fusion_base = self._off_and_fusion(base_features)

        points: list[dict[str, Any]] = []
        if attack_type == "pgd":
            epsilon_grid = sorted(
                {float(value) for value in (epsilons or [0.1, 0.2, 0.35])}
            )
            mlp = self.service.detectors.get("mlp")
            if mlp is None:
                raise RuntimeError("MLP detector is required for PGD")
            base_constants = [self._constants_for(record, constants) for record in originals]
            loss_fn = build_loss(
                space, HistoryConstants.from_records(base_constants), mlp
            )
            u_tensor = torch.from_numpy(u_origin)
            for epsilon in epsilon_grid:
                outcome = pgd(
                    loss_fn,
                    u_tensor,
                    float(epsilon),
                    steps=tm.pgd_steps,
                    step_size=min(tm.pgd_step_size, float(epsilon) / 2.0),
                )
                features = self._extract(space.decode(outcome.u), constants)
                off_flag, fusion_flag = self._off_and_fusion(features)
                monitor = QueryMonitor(self.monitor_config, self._scaler())
                monitor_flagged = np.zeros(n, dtype=bool)
                for index in range(n):
                    identity = f"lab:{rows[index]['nameOrig']}"
                    if bool(np.any(monitor.observe_batch(identity, features[index : index + 1]))):
                        monitor_flagged[index] = True
                blocked_on = fusion_flag | monitor_flagged
                points.append(
                    {
                        "x": float(epsilon),
                        "queries_per_sample": float(tm.pgd_steps),
                        "off": self._summary(off_flag, detected_before),
                        "on": self._summary(blocked_on, detected_before, monitor_flagged),
                    }
                )
            x_label = "Perturbation epsilon (normalised raw space)"
        else:
            budget_list = sorted({int(b) for b in (budgets or [5, 10, 25])})
            ensemble = self.service.detectors["ensemble"]
            ensemble_threshold = float(self.service.thresholds.thresholds["ensemble"])
            for budget in budget_list:
                crafted, diag = hopskipjump(
                    space,
                    u_origin,
                    extractor=lambda records: self._extract(records, constants),
                    scorer=ensemble.score,
                    threshold=ensemble_threshold,
                    query_budget=int(budget),
                    workers=int(workers),
                )
                features = self._extract(space.decode(crafted), constants)
                off_flag, _ = self._off_and_fusion(features)
                off_summary = self._summary(off_flag, detected_before)

                monitor = QueryMonitor(self.monitor_config, self._scaler())
                flagged_rows: set[int] = set()
                flag_lock = threading.Lock()

                def hook(
                    row: int,
                    feats: np.ndarray,
                    monitor: QueryMonitor = monitor,
                    flagged_rows: set[int] = flagged_rows,
                    flag_lock: threading.Lock = flag_lock,
                ) -> np.ndarray:
                    identity = f"lab:{rows[row]['nameOrig']}"
                    blocked = monitor.observe_batch(identity, feats)
                    if bool(np.any(blocked)):
                        with flag_lock:
                            flagged_rows.add(int(row))
                    return blocked

                crafted_monitored, diag_monitored = hopskipjump(
                    space,
                    u_origin,
                    extractor=lambda records: self._extract(records, constants),
                    scorer=ensemble.score,
                    threshold=ensemble_threshold,
                    query_budget=int(budget),
                    workers=int(workers),
                    query_hook=hook,
                )
                features_monitored = self._extract(
                    space.decode(crafted_monitored), constants
                )
                _off_monitored, fusion_monitored = self._off_and_fusion(features_monitored)
                monitor_flagged = np.array(
                    [index in flagged_rows for index in range(n)], dtype=bool
                )
                blocked_on = fusion_monitored | monitor_flagged
                points.append(
                    {
                        "x": int(budget),
                        "queries_per_sample": float(diag["queries_per_sample"]),
                        "queries_per_sample_monitored": float(
                            diag_monitored["queries_per_sample"]
                        ),
                        "off": off_summary,
                        "on": self._summary(blocked_on, detected_before, monitor_flagged),
                    }
                )
            x_label = "Query budget per sample"

        headline = points[-1] if points else None
        return {
            "attack_type": attack_type,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "samples": n,
            "rows_available": len(rows_all),
            "detected_before": int(detected_before.sum()),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "x_label": x_label,
            "points": points,
            "headline": headline,
            "definitions": {
                "off": "Weighted ensemble score compared with the frozen threshold only.",
                "on": (
                    "Query monitor (probing identity blocks the transaction) plus "
                    "any-member fusion (any detector at or above its frozen threshold flags)."
                ),
            },
            "monitor_config": {
                "window": self.monitor_config.window,
                "duplicate_distance": self.monitor_config.duplicate_distance,
                "min_near_duplicates": self.monitor_config.min_near_duplicates,
                "action": self.monitor_config.action,
            },
            "fusion_rule": "any-member frozen thresholds",
            "evaluation_path": (
                "in-process gateway scoring service (same detectors and thresholds as "
                "POST /v1/transactions)"
            ),
        }
