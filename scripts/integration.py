"""Exercise the installed service over TCP with a real Go client."""

import json
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.request import urlopen

import uvicorn

from preferencefit.service import create_app


def exercise():
    root = Path(__file__).resolve().parents[1]
    fixture = (root / "examples/batch.jsonl").read_text()
    run = json.loads(fixture)
    with tempfile.TemporaryDirectory() as work, socket.socket() as sock:
        database = Path(work) / "runs.sqlite3"
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        server = uvicorn.Server(
            uvicorn.Config(create_app(database), log_level="warning")
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        try:
            deadline = time.monotonic() + 15
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("service startup failed")
                time.sleep(0.02)
            for status in (201, 200):
                result = subprocess.run(
                    ["go", "run", "./cmd/batch", "-base", base],
                    cwd=root,
                    input=fixture,
                    text=True,
                    capture_output=True,
                    timeout=100,
                    check=True,
                )
                receipt = json.loads(result.stdout)
                if receipt != {"id": run["id"], "sequence": 1, "status": status}:
                    raise RuntimeError(receipt)
            with urlopen(f"{base}/runs/{run['id']}", timeout=10) as response:
                record = json.load(response)
            if record["data"] != run["data"] or "audit" not in record["report"]:
                raise RuntimeError("replay did not preserve data")
            with urlopen(f"{base}/series/demo/metrics", timeout=10) as response:
                history = json.load(response)
            if not history or any(r["previous"] is not None for r in history):
                raise RuntimeError("duplicate observation")
            print("Created and replayed one run with", len(history), "measurements")
        finally:
            server.should_exit = True
            thread.join(timeout=10)


if __name__ == "__main__":
    exercise()
