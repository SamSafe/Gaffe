"""Desktop and service entry point for a single Gaffe data directory."""

import errno
import os
from contextlib import contextmanager
from pathlib import Path

import uvicorn

from fpl_bot.config import DEFAULT_PORT
from fpl_bot.web.app import create_app


class AlreadyRunning(RuntimeError):
    pass


@contextmanager
def dashboard_lock(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    # Keep this file across runs. Closing the handle releases the OS lock on exit.
    with (folder / "dashboard.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise AlreadyRunning("Gaffe is already running for this data folder.") from exc
        yield


def run_server(port: int):
    # JobManager recovers interrupted jobs during app construction.
    with dashboard_lock(Path("data/web")):
        uvicorn.run(create_app(desktop_port=port), host="127.0.0.1", port=port)


def main():
    run_server(DEFAULT_PORT)


if __name__ == "__main__":
    main()
