"""Black-box decision-based attack (HopSkipJump) with an explicit query counter.

Uses IBM Adversarial Robustness Toolbox's implementation, wrapped in an oracle
that treats the *raw coordinate* as the input, repairs the record, recomputes every
derived feature and only then calls the detector. A detector never sees an
infeasible transaction, and the query budget is measured, not assumed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ghostwire.attacks.space import N_DIMS, AttackSpace

# ART's black-box estimator returns one-hot class predictions, so the oracle is a
# hard decision at the detector's frozen threshold -- exactly what a real attacker
# who can probe the API sees.
N_CLASSES = 2


@dataclass
class QueryLog:
    """Counts detector calls made by the attack."""

    queries: int = 0
    batches: int = 0


def build_oracle(
    space: AttackSpace,
    extractor: Callable[[list[dict[str, Any]]], np.ndarray],
    scorer: Callable[[np.ndarray], np.ndarray],
    threshold: float,
    log: QueryLog,
) -> Any:
    """ART ``BlackBoxClassifier`` whose ``predict_fn`` decodes, repairs and scores.

    Each call decodes the raw coordinates, repairs the books, recomputes every
    derived feature through the causal history and applies the frozen threshold.
    """
    from art.estimators.classification import BlackBoxClassifier

    def predict_fn(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        records = space.decode(x)
        features = extractor(records)
        scores = np.asarray(scorer(features), dtype=np.float64)
        log.queries += int(x.shape[0])
        log.batches += 1
        positive = (scores >= threshold).astype(np.int64)
        return np.eye(N_CLASSES, dtype=np.float32)[positive]

    return BlackBoxClassifier(
        predict_fn=predict_fn,
        input_shape=(N_DIMS,),
        nb_classes=N_CLASSES,
        clip_values=(0.0, 1.0),
    )


def hopskipjump(
    space: AttackSpace,
    u_origin: np.ndarray,
    *,
    extractor: Callable[[list[dict[str, Any]]], np.ndarray],
    scorer: Callable[[np.ndarray], np.ndarray],
    threshold: float,
    query_budget: int,
    norm: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Attack every row of ``u_origin`` with a decision-based attack.

    Returns the crafted coordinates and a diagnostics block with the measured query
    usage (total, mean per sample and the configured budget).
    """
    from art.attacks.evasion import HopSkipJump

    log = QueryLog()
    classifier = build_oracle(space, extractor, scorer, threshold, log)
    init_eval = max(2, min(query_budget // 4, 20))
    attack = HopSkipJump(
        classifier=classifier,
        batch_size=1,
        targeted=False,
        norm=norm,
        max_iter=max(2, query_budget // 5),
        max_eval=query_budget,
        init_eval=init_eval,
        init_size=min(max(init_eval, 4), query_budget),
    )
    x = np.asarray(u_origin, dtype=np.float32)
    y = np.ones(x.shape[0], dtype=np.int64)  # original class: fraud
    adversarial = attack.generate(x=x, y=y)
    adversarial = np.clip(np.asarray(adversarial, dtype=np.float64), 0.0, 1.0)
    diagnostics = {
        "query_budget": query_budget,
        "queries_total": log.queries,
        "queries_per_sample": log.queries / max(x.shape[0], 1),
        "predict_batches": log.batches,
    }
    return adversarial, diagnostics
