"""Start one grader server per listed GPU, each pinned to its own block of cores, and print the URLs to pass as
`grader_urls`. The count follows the launch:

    python -m assay.kernel.servers --gpus 6,7 --cpus 48-55,56-63 --base-port 8765

Waits for every server's `/health`, then stays up until interrupted, stopping them all."""

import argparse
import os
import subprocess
import sys
import time
import urllib.request

HEALTH_WAIT_S = 300


def start(gpus: list[str], cpu_blocks: list[str], base_port: int) -> list[tuple[subprocess.Popen, str]]:
    if cpu_blocks and len(cpu_blocks) != len(gpus):
        raise SystemExit(f"--cpus gives {len(cpu_blocks)} core blocks for {len(gpus)} GPUs; give one per GPU")
    servers = []
    for i, gpu in enumerate(gpus):
        port = base_port + i
        command = [sys.executable, "-m", "assay.kernel.server", "--port", str(port)]
        if cpu_blocks:
            command += ["--cpus", cpu_blocks[i]]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        servers.append((subprocess.Popen(command, env=env), f"http://127.0.0.1:{port}"))
    deadline = time.monotonic() + HEALTH_WAIT_S
    for process, url in servers:
        while True:
            if process.poll() is not None:
                raise SystemExit(f"grader server {url} exited with {process.returncode}")
            try:
                urllib.request.urlopen(f"{url}/health", timeout=2)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise SystemExit(f"grader server {url} not healthy after {HEALTH_WAIT_S} s") from None
                time.sleep(1)
    return servers


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", required=True, help="GPU indices, one server each, e.g. 6,7")
    parser.add_argument("--cpus", default="", help="one core block per GPU, e.g. 48-55,56-63")
    parser.add_argument("--base-port", type=int, default=8765)
    args = parser.parse_args()
    cpu_blocks = [b for b in args.cpus.split(",") if b] if args.cpus else []
    running = start(args.gpus.split(","), cpu_blocks, args.base_port)
    sys.stdout.write(" ".join(url for _, url in running) + "\n")
    sys.stdout.flush()
    try:
        while all(process.poll() is None for process, _ in running):
            time.sleep(5)
    finally:
        for process, _ in running:
            process.kill()
