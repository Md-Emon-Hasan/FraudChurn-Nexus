"""
Latency measurement through the production service layer.

Calls go through ``backend.services`` with the real artifacts loaded and the
SQLite write enabled, so the numbers include validation, feature assembly,
inference and persistence — everything a real request pays for. The HTTP hop
itself is excluded; that part is network, not model.
"""
import time

from backend.evaluation.metrics import latency_percentiles


def measure(call, payloads, n_requests=500, warmup=50):
    """Time ``call(payload)`` repeatedly and return percentile statistics.

    ``warmup`` iterations run first and are discarded, so one-off costs such
    as lazily built lookup tables do not land in the percentiles.
    """
    if not payloads:
        return latency_percentiles([])

    for i in range(warmup):
        call(payloads[i % len(payloads)])

    samples = []
    for i in range(n_requests):
        payload = payloads[i % len(payloads)]
        start = time.perf_counter()
        call(payload)
        samples.append((time.perf_counter() - start) * 1000.0)

    return latency_percentiles(samples)
