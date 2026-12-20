"""Prometheus metrics via the official client. One registry per app instance (keeps tests isolated)."""
from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

BUCKETS_MS = (0.5, 1, 2.5, 5, 10, 25, 50, 100, 250, 500, 1000)


class AppMetrics:
    def __init__(self):
        r = self.registry = CollectorRegistry()
        self.requests = Counter("http_requests_total", "HTTP requests", ["route", "status"], registry=r)
        self.latency = Histogram("http_request_duration_ms", "Request latency (ms)", ["route"], buckets=BUCKETS_MS,
                                 registry=r)
        self.stage = Histogram("search_stage_ms", "Search stage latency (ms)", ["engine", "stage"], buckets=BUCKETS_MS,
                               registry=r)
        self.cache = Counter("cache_requests_total", "Candidate cache lookups", ["layer", "result"], registry=r)
        self.cache_errors = Counter("cache_errors_total", "Cache backend errors", ["layer"], registry=r)
        self.degraded = Counter("search_degraded_total", "Searches served by a fallback path", ["reason"], registry=r)
        self.rate_limited = Counter("rate_limited_total", "Requests rejected by the rate limiter", registry=r)
        self.inventory = Counter("inventory_events_total", "Inventory events", ["result"], registry=r)
        self.persisted = Counter("writer_items_persisted_total", "Rows persisted by write-behind", ["writer"], registry=r)
        self.dropped = Counter("writer_items_dropped_total", "Rows dropped after retries", ["writer"], registry=r)
        self.queue = Gauge("writer_queue_depth", "Write-behind queue depth", ["writer"], registry=r)
        self.l1_items = Gauge("candidate_cache_l1_items", "Entries in the in-process cache", registry=r)

    def render(self) -> bytes:
        return generate_latest(self.registry)
