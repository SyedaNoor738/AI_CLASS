"""Performance monitoring: JSON execution traces and metrics collection."""

from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from typing import Any, Dict, Optional

import numpy as np

from cep_rag.models import ExecutionTrace, TokenUsage


class ExecutionTracer:
    """Records the complete execution trace for a single query."""

    def __init__(self, trace_id: Optional[str] = None):
        self.trace_id = trace_id or f"trace_{int(time.time() * 1000)}"
        self.execution_trace = ExecutionTrace()
        self.steps: list = []

    def start(self, query: str) -> None:
        self.execution_trace.query = query
        self.execution_trace.latency_ms = 0.0

    def record_step(self, agent: str, action: str, detail: str = "", token_usage: Optional[TokenUsage] = None) -> None:
        self.steps.append(
            {
                "agent": agent,
                "action": action,
                "detail": detail,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "token_usage": token_usage.model_dump() if token_usage else None,
            }
        )
    def finish(self, **overrides) -> ExecutionTrace:
        merged = self.execution_trace
        for key, value in overrides.items():
            setattr(merged, key, value)
        return merged

    def to_dict(self) -> Dict[str, Any]:
        return json.loads(self.execution_trace.model_dump_json())

    def save(self, path) -> None:
        import json as _json

        payload = self.to_dict()
        payload["trace_id"] = self.trace_id
        payload["steps"] = self.steps
        with open(path, "w") as handle:
            _json.dump(payload, handle, indent=2, default=str)


class LatencyMetrics:
    """Latency / token bookkeeping per query."""

    def __init__(self):
        self._samples: list = []

    @contextmanager
    def measure(self):
        start = time.monotonic()
        yield
        elapsed_ms = (time.monotonic() - start) * 1000
        self._samples.append(elapsed_ms)
        return elapsed_ms

    def samples(self) -> list:
        return list(self._samples)

    def latency_p95(self) -> float:
        samples = sorted(self._samples)
        if not samples:
            return 0.0
        idx = int(np.ceil(0.95 * len(samples))) - 1
        return samples[min(idx, len(samples) - 1)]

    def reset(self) -> None:
        self._samples = []

    def record_sample(self, elapsed_ms: float) -> None:
        self._samples.append(elapsed_ms)


def compute_retrieval_metrics(retrieved: list, relevant_ids: list, k: int = 5) -> Dict[str, float]:
    """Recall@k, MRR and nDCG@k over retrieved doc ids."""
    retrieved_ids = [d for d in retrieved if d]
    relevant = set(relevant_ids)

    hits = sum(1 for d in retrieved_ids[:k] if d in relevant)
    recall = hits / len(relevant) if relevant else 0.0

    rr = 0.0
    for i, d in enumerate(retrieved_ids[:k], start=1):
        if d in relevant:
            rr = 1.0 / i
            break
    mrr = rr

    # nDCG@k with simple graded relevance (1.0 for relevant)
    gains = [1.0 if d in relevant else 0.0 for d in retrieved_ids[:k]]
    discounts = [1.0 / math.log2(i + 2) for i in range(1, len(gains) + 1)]
    dcg = sum(g / discounts[i - 1] for i, g in enumerate(gains, start=1))
    ideal_gains = sorted(gains, reverse=True)
    ideal_dcg = sum(g / discounts[i - 1] for i, g in enumerate(ideal_gains, start=1))
    ndcg = dcg / ideal_dcg if ideal_dcg > 0 else 0.0

    return {"recall_at_k": recall, "mrr": mrr, "ndcg_at_k": ndcg}
