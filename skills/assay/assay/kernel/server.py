"""The warm grader as a local HTTP server, for clusters whose compute nodes have no outside network. Run one per
spare GPU, pinned with `CUDA_VISIBLE_DEVICES`, and point `KernelEnvironment(grader_backend="http", grader_urls=...)`
at them over localhost:

    CUDA_VISIBLE_DEVICES=7 python -m assay.kernel.server --port 8765 --cpus 56-63

or several at once with `python -m assay.kernel.servers`.

`POST /grade` takes `{"task": ..., "request": ...}` and returns the record; `GET /health` answers once the worker pool
is up. Requests are graded one at a time, so a timing never shares the GPU with another kernel."""

import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from assay.kernel import grader
from assay.kernel.pool import WorkerPool
from assay.kernel.records import Request
from assay.kernel.task import Task

MAX_BODY_BYTES = 8 * 1024 * 1024


class _GraderHandler(BaseHTTPRequestHandler):
    runner = None
    lock = threading.Lock()

    def _reply(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802  (the name http.server dispatches to)
        if self.path == "/health":
            self._reply(200, {"ok": True})
        else:
            self._reply(404, {"error": "unknown path"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/grade":
            self._reply(404, {"error": "unknown path"})
            return
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_BODY_BYTES:
            self._reply(413, {"error": "request too large"})
            return
        try:
            payload = json.loads(self.rfile.read(length))
            request, task = Request.from_json(payload["request"]), Task.from_json(payload["task"])
        except (KeyError, ValueError, TypeError) as error:
            self._reply(400, {"error": f"{type(error).__name__}: {error}"})
            return
        with self.lock:  # one grade at a time on this GPU
            record = grader.grade(request, task, runner=self.runner)
        self._reply(200, record.to_json())

    def log_message(self, format: str, *args) -> None:  # noqa: A002  (http.server's signature)
        return


def parse_cpus(spec: str) -> set[int]:
    """`"16-23,40"` -> {16, ..., 23, 40}."""
    cpus: set[int] = set()
    for part in filter(None, spec.split(",")):
        low, _, high = part.partition("-")
        cpus.update(range(int(low), int(high or low) + 1))
    return cpus


def serve(port: int, host: str = "127.0.0.1", cpus: set[int] | None = None) -> None:
    """Serve grades on `port`. `cpus` pins this server and the workers it spawns to those cores, kept apart from
    the trainer's, so a shared node's CPU load does not reach the timings."""
    if cpus:
        os.sched_setaffinity(0, cpus)
    _GraderHandler.runner = staticmethod(grader.warm_runner(WorkerPool()))  # a plain function, never bound
    ThreadingHTTPServer((host, port), _GraderHandler).serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--cpus", default="", help="cores to pin to, e.g. 16-23")
    args = parser.parse_args()
    serve(args.port, args.host, parse_cpus(args.cpus))
