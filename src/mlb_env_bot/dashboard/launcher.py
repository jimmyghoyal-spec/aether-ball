"""Starting the dashboard the way a person starts an app.

`envbot dashboard` blocks a terminal, which is right for development and wrong
for something you want to open, look at, and come back to. This module is what
the macOS bundle calls: it checks whether the server is already up, starts it
detached if not, waits until it actually answers, and opens a browser.

The distinction that matters is between "the process started" and "the server
answers". Uvicorn takes a moment to bind, and the dashboard reads a feature
store on its first request, so a launcher that opens the browser the instant it
spawns a process shows an error page perhaps half the time. This one waits for
a real response.
"""

import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

READY_TIMEOUT_S = 45.0
"""How long to wait for the server to answer before giving up.

Generous because the first request builds the overview: it flags every game in
the season and detects residuals across more than a thousand of them. That is
about half a second warm and several seconds on a cold cache.
"""

POLL_INTERVAL_S = 0.25


@dataclass(frozen=True, slots=True)
class LaunchResult:
    """What happened when the app was opened.

    Attributes:
        url: Where the dashboard is.
        already_running: Whether a server was found rather than started.
        started: Whether this call started one.
        ready: Whether the server answered before the timeout.
        detail: One line for a human.
    """

    url: str
    already_running: bool
    started: bool
    ready: bool
    detail: str


def port_is_open(host: str, port: int, timeout: float = 0.4) -> bool:
    """Whether something is listening.

    A plain TCP connect rather than an HTTP request: this is asked repeatedly
    and in a tight loop, and it must not care what the listener replies.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(timeout)
        return probe.connect_ex((host, port)) == 0


def responds(url: str, timeout: float = 3.0) -> bool:
    """Whether the dashboard actually serves its page.

    Distinct from the port being open. A process can be bound and still be
    importing pandas, and opening a browser at that moment shows a failure the
    user has no way to interpret.
    """
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return bool(200 <= response.status < 400)
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def wait_until_ready(url: str, timeout: float = READY_TIMEOUT_S) -> bool:
    """Poll until the dashboard answers, or give up."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if responds(url):
            return True
        time.sleep(POLL_INTERVAL_S)
    return False


def log_path(settings: Settings) -> Path:
    """Where a detached server writes what it says.

    A background process whose output goes nowhere is undebuggable, and this
    one is started by a double click with no terminal attached.
    """
    return settings.project_root / "data" / "logs" / "dashboard.log"


def start_detached(settings: Settings) -> subprocess.Popen[bytes]:
    """Start the server so it outlives this process.

    A new session, so closing the launching terminal -- or the Finder handing
    off and exiting -- does not take the server with it.
    """
    destination = log_path(settings)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = destination.open("ab")

    venv_python = settings.project_root / ".venv" / "bin" / "python"
    interpreter = str(venv_python) if venv_python.exists() else sys.executable

    return subprocess.Popen(
        [interpreter, "-m", "mlb_env_bot.cli", "dashboard"],
        cwd=settings.project_root,
        stdout=handle,
        stderr=handle,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )


def open_browser(url: str) -> None:
    """Hand the URL to whatever the user's browser is.

    `open` rather than the webbrowser module: this runs from an app bundle
    where the Python-level browser detection is less reliable than asking
    Launch Services, which already knows the default.
    """
    subprocess.run(["open", url], check=False)


def launch(settings: Settings | None = None, *, open_page: bool = True) -> LaunchResult:
    """Make the dashboard available, and show it.

    Idempotent on purpose: opening the app twice should focus the same
    dashboard, not bind a second port or fail. That is what a person expects
    from an icon they can click more than once.

    Args:
        settings: Settings override.
        open_page: Open a browser once the server answers.

    Returns:
        What happened.
    """
    resolved = settings or get_settings()
    host, port = resolved.dashboard_host, resolved.dashboard_port
    url = f"http://{host}:{port}/"

    if port_is_open(host, port):
        if open_page:
            open_browser(url)
        return LaunchResult(url, True, False, True, "already running")

    start_detached(resolved)
    ready = wait_until_ready(url)

    if ready and open_page:
        open_browser(url)

    detail = (
        "started"
        if ready
        else f"started but did not answer within {READY_TIMEOUT_S:.0f}s; see {log_path(resolved)}"
    )
    log.info("dashboard_launch", url=url, ready=ready)
    return LaunchResult(url, False, True, ready, detail)


def stop(settings: Settings | None = None) -> bool:
    """Stop a running dashboard.

    Matched on the command line rather than a PID file, because a PID file
    outlives a crash and then points at nothing, or worse at whatever process
    reused the number.

    Returns:
        Whether anything was stopped.
    """
    resolved = settings or get_settings()
    found = subprocess.run(
        ["pgrep", "-f", "mlb_env_bot.cli dashboard"],
        capture_output=True,
        text=True,
        check=False,
    )
    pids = [line for line in found.stdout.split() if line.isdigit()]
    if not pids:
        return False

    subprocess.run(["kill", *pids], check=False)
    for _ in range(20):
        if not port_is_open(resolved.dashboard_host, resolved.dashboard_port):
            return True
        time.sleep(POLL_INTERVAL_S)
    return True
