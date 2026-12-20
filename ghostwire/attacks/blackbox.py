"""Black-box decision-based attack (HopSkipJump) with an explicit query counter.

Uses IBM Adversarial Robustness Toolbox's implementation, wrapped in an oracle
that treats the *raw coordinate* as the input, repairs the record, recomputes every
derived feature and only then calls the detector. A detector never sees an
infeasible transaction, and the query budget is measured, not assumed.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ghostwire.attacks.space import N_DIMS, AttackSpace

# ART's black-box estimator returns one-hot class predictions, so the oracle is a
# hard decision at the detector's frozen threshold -- exactly what a real attacker
# who can probe the API sees.
N_CLASSES = 2


class QueryCapError(Exception):
    """Raised when one row uses more oracle queries than the safety cap."""



@dataclass
class QueryLog:
    """Counts detector calls made by the attack."""

    queries: int = 0
    batches: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, queries: int, batches: int) -> None:
        """Thread-safe counter update."""
        with self._lock:
            self.queries += queries
            self.batches += batches


def build_oracle(
    space: AttackSpace,
    extractor: Callable[[list[dict[str, Any]]], np.ndarray],
    scorer: Callable[[np.ndarray], np.ndarray],
    threshold: float,
    log: QueryLog,
    *,
    row: int = 0,
    query_hook: Callable[[int, np.ndarray], np.ndarray] | None = None,
    max_queries: int | None = None,
) -> Any:
    """ART ``BlackBoxClassifier`` whose ``predict_fn`` decodes, repairs and scores.

    Each call decodes the raw coordinates of one attacked sample (``row``), repairs
    the books, recomputes every derived feature through the causal history and
    applies the frozen threshold. ART splits a query batch by ``batch_size``, so
    every point in the batch belongs to the same original row.
    """
    from art.estimators.classification import BlackBoxClassifier

    row_queries = [0]

    def predict_fn(x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        row_queries[0] += int(x.shape[0])
        if max_queries is not None and row_queries[0] > max_queries:
            # Stop the ART loop: a blocked or constant oracle gives no step and
            # would otherwise spin forever in its epsilon search.
            raise QueryCapError
        records = space.decode_for_row(x, row)
        features = extractor(records)
        scores = np.asarray(scorer(features), dtype=np.float64)
        if query_hook is not None:
            blocked = np.asarray(query_hook(row, features), dtype=bool)
            # Blocked or degraded responses return the constant "flagged" decision.
            scores = np.where(blocked, np.inf, scores)
        log.add(int(x.shape[0]), 1)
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
    workers: int = 1,
    query_hook: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Attack every row of ``u_origin`` with a decision-based attack.

    Each sample is attacked with its own oracle row, so repair, bounds and history
    always belong to that sample. ``workers`` threads run samples concurrently.
    Returns the crafted coordinates and a diagnostics block with the measured query
    usage (total, mean per sample and the configured budget). An optional
    ``query_hook(row, features) -> blocked_mask`` lets a query monitor inspect
    every oracle call and turn flagged queries into a constant positive decision.
    """
    from art.attacks.evasion import HopSkipJump

    log = QueryLog()
    init_eval = max(2, min(query_budget // 4, 20))
    x = np.asarray(u_origin, dtype=np.float32)

    # Hard cap per row so a constant oracle (e.g. a blocking monitor) terminates.
    row_cap = max(int(query_budget) * 8, 64)
    capped_rows: list[int] = []
    capped_lock = threading.Lock()

    def run_row(row: int) -> np.ndarray:
        classifier = build_oracle(
            space,
            extractor,
            scorer,
            threshold,
            log,
            row=row,
            query_hook=query_hook,
            max_queries=row_cap,
        )
        attack = HopSkipJump(
            classifier=classifier,
            batch_size=64,
            targeted=False,
            norm=norm,
            verbose=False,  # progress bars can raise OSError on a closed Windows stream
            max_iter=max(2, query_budget // 5),
            max_eval=query_budget,
            init_eval=init_eval,
            init_size=min(max(init_eval, 4), query_budget),
        )
        y = np.ones(1, dtype=np.int64)  # original class: fraud
        try:
            crafted = attack.generate(x=x[row : row + 1], y=y)
        except QueryCapError:
            with capped_lock:
                capped_rows.append(row)
            return x[row].astype(np.float64)
        return np.asarray(crafted, dtype=np.float64)[0]

    n_samples = x.shape[0]
    if workers > 1 and n_samples > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            adversarial = np.stack(list(pool.map(run_row, range(n_samples))))
    else:
        adversarial = np.stack([run_row(row) for row in range(n_samples)])
    adversarial = np.clip(adversarial, 0.0, 1.0)
    diagnostics = {
        "query_budget": query_budget,
        "queries_total": log.queries,
        "queries_per_sample": log.queries / max(x.shape[0], 1),
        "predict_batches": log.batches,
        "workers": int(workers),
        "query_cap_per_row": row_cap,
        "capped_rows": len(capped_rows),
    }
    return adversarial, diagnostics
