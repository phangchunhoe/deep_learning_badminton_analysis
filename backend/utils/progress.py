# utils/progress.py
"""In-memory progress of running /analysis jobs, polled by GET /analysis/progress/{job_id}."""

import threading
import time

_jobs = {}
_lock = threading.Lock()
_TTL_S = 600          # forget jobs not touched for this long


def start(job_id):
    if not job_id:
        return
    now = time.time()
    with _lock:
        for k in [k for k, v in _jobs.items() if now - v["updated"] > _TTL_S]:
            del _jobs[k]
        _jobs[job_id] = {"phase": "queued", "done": 0, "total": 0, "updated": now}


def update(job_id, **fields):
    if not job_id:
        return
    with _lock:
        job = _jobs.get(job_id)
        if job is not None:
            job.update(fields, updated=time.time())


def snapshot(job_id):
    with _lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None