"""Local process controller for the standalone REST/MCP server scripts."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from . import settings
from ._api_outputs import RUN_OPTION, clean_downloaded

_MODEL = "qwen-image-2.1"
_STATE = settings.HOME / "api-server.json"
_LOG = settings.HOME / "api-server.log"
_HTTP = build_opener(ProxyHandler({}))


class _ServiceError(Exception):
    pass


def _token_arg(token: str) -> str:
    return f"{RUN_OPTION}={token}"


@dataclass(frozen=True)
class _Server:
    pid: int
    token: str
    host: str
    port: int
    output_dir: str | None = None

    @property
    def url(self) -> str:
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(self.host, self.host)
        return f"http://[{host}]:{self.port}" if ":" in host else f"http://{host}:{self.port}"

    def running(self) -> bool:
        # An old PID file must not match an unrelated or manually started server.
        command = subprocess.run(
            ["/bin/ps", "-ww", "-p", str(self.pid), "-o", "command="], capture_output=True, text=True
        ).stdout
        return _token_arg(self.token) in command.split()

    def listening(self) -> bool:
        return subprocess.run(
            ["/usr/sbin/lsof", "-nP", "-a", "-p", str(self.pid), f"-iTCP:{self.port}", "-sTCP:LISTEN"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode == 0

    def request(self, path: str, method: str = "GET") -> dict:
        try:
            with _HTTP.open(Request(self.url + path, method=method), timeout=5) as response:
                return json.load(response)
        except HTTPError as error:
            with error:
                detail = error.read().decode(errors="replace")
            raise _ServiceError(f"{method} {path}: HTTP {error.code}: {detail}") from error


@contextmanager
def _lock():
    with _STATE.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _read_state() -> _Server | None:
    try:
        return _Server(**json.loads(_STATE.read_text()))
    except FileNotFoundError:
        return None


def _launch() -> _Server:
    if not 1 <= settings.PORT <= 65535:
        raise _ServiceError("IMAGEGEN_PORT must be between 1 and 65535")
    output_dir = str(settings.OUTPUT_DIR.resolve())
    token = uuid.uuid4().hex
    with _LOG.open("ab") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", "-X", _token_arg(token), "-m", "imagegen"],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    server = _Server(process.pid, token, settings.HOST, settings.PORT, output_dir)
    pending = _STATE.with_suffix(".tmp")
    try:
        pending.write_text(json.dumps(asdict(server)))
        pending.replace(_STATE)
    except (OSError, KeyboardInterrupt):
        with suppress(ProcessLookupError):
            process.terminate()
        raise
    finally:
        pending.unlink(missing_ok=True)
    return server


def _wait_for_api(server: _Server) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if not server.running():
            raise _ServiceError("API server exited during startup")
        if server.listening():
            try:
                if server.request("/api/health").get("ok"):
                    return
            except OSError:
                pass  # The socket can open before the HTTP server is ready.
        time.sleep(0.25)
    raise _ServiceError("API server did not become ready within 30 seconds")


def _wait_for_model(server: _Server) -> None:
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if not server.running():
            raise _ServiceError("API server stopped while loading the model")
        state = server.request("/api/status")["engine"]
        if state["status"] == "ready" and state["model_id"] == _MODEL:
            return
        if state["status"] != "loading":
            raise _ServiceError(state["message"])
        time.sleep(1)
    raise _ServiceError("Model did not become ready within 10 minutes")


def _terminate(server: _Server) -> None:
    for sig, timeout in ((signal.SIGTERM, 10), (signal.SIGKILL, 2)):
        if not server.running():
            break
        with suppress(ProcessLookupError):
            os.kill(server.pid, sig)
        deadline = time.monotonic() + timeout
        while server.running() and time.monotonic() < deadline:
            time.sleep(0.25)
    if server.running():
        raise _ServiceError(f"API server PID {server.pid} did not stop")


def _start() -> None:
    with _lock():
        server = _read_state()
        created = server is None or not server.running()
        if created:
            server = _launch()
        elif (server.host, server.port) != (settings.HOST, settings.PORT):
            raise _ServiceError(f"The managed API is already running at {server.url}; stop it before changing the address")

    ready = False
    try:
        print(f"Waiting for {server.url} and {_MODEL}…", flush=True)
        _wait_for_api(server)
        server.request(f"/api/models/{_MODEL}/load", "POST")
        _wait_for_model(server)
        ready = True
    finally:
        if created and not ready:
            with _lock():
                if _read_state() == server:
                    _terminate(server)
                    _STATE.unlink(missing_ok=True)

    print(f"API ready at {server.url} (PID {server.pid}). Log: {_LOG}")


def _stop() -> None:
    with _lock():
        server = _read_state()
        if server is None:
            print("No API server started by these scripts is running.")
            return
        if server.running():
            if server.listening():
                try:
                    server.request("/api/unload", "POST")
                except (OSError, _ServiceError) as error:
                    print(f"Could not unload the model before stopping: {error}", file=sys.stderr)
            _terminate(server)
            print("API server stopped.")
        else:
            print("The managed API server is no longer running.")

        if server.output_dir is not None:
            removed = clean_downloaded(Path(server.output_dir), server.token)
            if removed:
                print(f"Removed {removed} downloaded image(s) from the server.")
        _STATE.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "stop"))
    args = parser.parse_args()
    try:
        if args.action == "start":
            _start()
        else:
            _stop()
    except (_ServiceError, OSError, ValueError) as error:
        print(f"{error}. See {_LOG}.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
