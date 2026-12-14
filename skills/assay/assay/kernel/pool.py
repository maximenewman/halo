"""Pre-spawned single-use workers for the warm grader. Each worker is a fresh interpreter, started with `spawn`,
that imports the kernel stacks ahead of time, runs exactly one role (reference or candidate) and exits; a background
thread keeps `spares` of them waiting. A call pays no import cost, and one candidate never shares a process with
another, so isolation is the same as starting a process per role."""

import importlib
import multiprocessing
import os
import subprocess
import threading
import traceback
from multiprocessing.connection import Connection

SPARES = 4
# Comma-separated modules a worker imports while it waits, beside torch and the executor: the vLLM grader image lists
# vLLM's MoE modules here, which its baselines import and which take about 11 s.
PREIMPORT_ENV = "ASSAY_WORKER_PREIMPORT"


def _worker_main(conn: Connection) -> None:
    """Import everything and create the CUDA context, report ready, run the one job sent, send its result back and
    exit."""
    import torch  # noqa: PLC0415  (imported in the worker, which is the point of the pool)

    from assay.kernel import execute  # noqa: PLC0415

    for name in filter(None, os.environ.get(PREIMPORT_ENV, "").split(",")):
        importlib.import_module(name)
    torch.empty(1, device="cuda")  # create the CUDA context now, not inside the timed-out job
    roles = {"reference": execute.run_reference, "candidate": execute.run_candidate}
    conn.send("ready")
    role, job = conn.recv()
    try:
        conn.send(("ok", roles[role](job)))
    except BaseException:  # noqa: BLE001  (everything the job raises is the parent's to report)
        conn.send(("error", traceback.format_exc()))
    conn.close()


class WorkerPool:
    def __init__(self, spares: int = SPARES) -> None:
        self.context = multiprocessing.get_context("spawn")
        self.spares = spares
        self.ready: list[tuple[multiprocessing.Process, Connection]] = []
        self.lock = threading.Condition()
        for _ in range(spares):
            self._spawn_async()

    def _spawn_async(self) -> None:
        threading.Thread(target=self._spawn, daemon=True).start()

    def _spawn(self) -> None:
        parent, child = self.context.Pipe()
        process = self.context.Process(target=_worker_main, args=(child,), daemon=True)
        process.start()
        child.close()
        if parent.recv() != "ready":
            process.kill()
            return
        with self.lock:
            self.ready.append((process, parent))
            self.lock.notify()

    def run(self, role: str, job: dict, timeout: float) -> dict:
        """`role` on `job` in a fresh worker. Raises `subprocess.TimeoutExpired` past `timeout` (the worker is
        killed) and `RuntimeError` with the worker's traceback when the job raises or the worker dies."""
        with self.lock:
            while not self.ready:
                self.lock.wait()
            process, conn = self.ready.pop(0)
        self._spawn_async()
        try:
            conn.send((role, job))
            if not conn.poll(timeout):
                process.kill()
                raise subprocess.TimeoutExpired(role, timeout)
            status, payload = conn.recv()
        except (EOFError, OSError) as error:
            raise RuntimeError(f"{role} worker died: {error}") from error
        finally:
            conn.close()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
        if status == "error":
            raise RuntimeError(payload)
        return payload
