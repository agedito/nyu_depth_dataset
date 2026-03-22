from __future__ import annotations

import asyncio
import json
import sys
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
from prepare_nyu import prepare

app = FastAPI(title="NYU Depth v2 Dataset Preparer")

_INDEX = Path(__file__).parent / "index.html"


# ── Job state ─────────────────────────────────────────────────────────────────

_lock   = threading.Lock()
_job: dict = {"running": False, "events": []}


def _emit(ev: dict) -> None:
    with _lock:
        _job["events"].append(ev)


def _run(out_dir: str, mat_path: str | None, splits_path: str | None) -> None:
    try:
        prepare(
            out_dir     = Path(out_dir),
            mat_path    = Path(mat_path)    if mat_path    else None,
            splits_path = Path(splits_path) if splits_path else None,
            progress_cb = _emit,
        )
    except Exception as e:
        _emit({"phase": "error", "pct": 0, "msg": str(e)})
    finally:
        with _lock:
            _job["running"] = False


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index():
    return _INDEX.read_text(encoding="utf-8")


class PrepareRequest(BaseModel):
    out_dir:     str
    mat_path:    str | None = None
    splits_path: str | None = None


@app.post("/prepare")
def start_prepare(req: PrepareRequest):
    with _lock:
        if _job["running"]:
            raise HTTPException(409, "A job is already running")
        _job["running"] = True
        _job["events"]  = []

    thread = threading.Thread(
        target=_run,
        args=(req.out_dir, req.mat_path, req.splits_path),
        daemon=True,
    )
    thread.start()
    return {"started": True}


@app.get("/stream")
async def stream():
    async def _gen():
        cursor = 0
        while True:
            with _lock:
                events  = _job["events"]
                running = _job["running"]

            while cursor < len(events):
                ev = events[cursor]
                yield f"data: {json.dumps(ev)}\n\n"
                cursor += 1
                if ev.get("phase") in ("done", "error"):
                    return

            if not running and cursor >= len(events):
                return

            await asyncio.sleep(0.2)

    return StreamingResponse(_gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/status")
def status():
    with _lock:
        events  = list(_job["events"])
        running = _job["running"]
    last = events[-1] if events else {}
    return {"running": running, "last": last, "n_events": len(events)}


@app.post("/cancel")
def cancel():
    # Cooperative cancel: not possible mid-download, but we can mark not-running
    # so the next iteration of the thread stops being tracked.
    with _lock:
        _job["running"] = False
    return {"cancelled": True}
