"""Structured JSON logs and Prometheus-format metrics (hand-rolled; no client library available)."""
from __future__ import annotations

import json
import logging
import sys
import threading
import time
from collections import defaultdict

DEFAULT_BUCKETS_MS = (1, 2.5, 5, 10, 25, 50, 100, 250, 500, 1000)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
             "level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        extra = getattr(record, "fields", None)
        if extra:
            d.update(extra)
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d, default=str)


def setup_logging(level: str = "INFO") -> None:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(level)


def _labels(labels: dict) -> str:
    if not labels:
        return ""
    return "{" + ",".join(f'{k}="{v}"' for k, v in sorted(labels.items())) + "}"


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.counters: dict[tuple, float] = defaultdict(float)
        self.gauges: dict[tuple, float] = {}
        self.hists: dict[tuple, list] = {}
        self.help: dict[str, str] = {}

    def inc(self, name: str, value: float = 1.0, **labels):
        with self._lock:
            self.counters[(name, tuple(sorted(labels.items())))] += value

    def set_gauge(self, name: str, value: float, **labels):
        with self._lock:
            self.gauges[(name, tuple(sorted(labels.items())))] = value

    def observe(self, name: str, value_ms: float, buckets=DEFAULT_BUCKETS_MS, **labels):
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            h = self.hists.get(key)
            if h is None:
                h = self.hists[key] = [list(buckets), [0] * len(buckets), 0.0, 0]
            for i, b in enumerate(h[0]):
                if value_ms <= b:
                    h[1][i] += 1
            h[2] += value_ms
            h[3] += 1

    def render(self) -> str:
        out = []
        with self._lock:
            for (name, lab), v in sorted(self.counters.items()):
                out.append(f"{name}{_labels(dict(lab))} {v}")
            for (name, lab), v in sorted(self.gauges.items()):
                out.append(f"{name}{_labels(dict(lab))} {v}")
            for (name, lab), (bk, cnt, total, n) in sorted(self.hists.items()):
                for b, c in zip(bk, cnt):
                    out.append(f"{name}_bucket{_labels({**dict(lab), 'le': b})} {c}")
                out.append(f"{name}_bucket{_labels({**dict(lab), 'le': '+Inf'})} {n}")
                out.append(f"{name}_sum{_labels(dict(lab))} {total}")
                out.append(f"{name}_count{_labels(dict(lab))} {n}")
        return "\n".join(out) + "\n"
