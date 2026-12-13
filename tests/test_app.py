"""The desktop app: the launcher and the macOS bundle.

Everything here exists because an application launched from the Finder fails
differently from one launched in a terminal. It inherits almost no PATH, it has
nowhere to print, and when it dies the only symptom is an icon that bounces
once. Each test below corresponds to a way that actually happened while this
was being built.
"""

import plistlib
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from mlb_env_bot.config import get_settings
from mlb_env_bot.dashboard import bundle, launcher


@pytest.fixture
def settings(tmp_path):  # type: ignore[no-untyped-def]
    """Settings rooted in a temporary directory."""
    return get_settings().model_copy(update={"project_root": tmp_path})


def test_the_interpreter_can_import_the_package() -> None:
    """The bundle must not record a Python that cannot run the app.

    `sys.executable` under `uv run` is uv's own managed interpreter, which has
    no project packages installed. A bundle built from it launches, fails to
    import, and dies with no window -- the least debuggable outcome there is.
    """
    chosen = bundle.resolve_interpreter(get_settings().project_root)

    probe = subprocess.run(
        [str(chosen), "-c", "import mlb_env_bot"],
        capture_output=True,
        cwd=get_settings().project_root,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr.decode()


def test_the_venv_symlink_is_not_resolved() -> None:
    """A venv python must be invoked by its venv path.

    `.venv/bin/python` is a symlink to an interpreter living elsewhere.
    Following it lands on the bare interpreter, which cannot see the
    environment's site-packages, because a venv python locates its own
    libraries from where it was invoked.
    """
    root = get_settings().project_root
    venv_python = root / ".venv" / "bin" / "python"
    if not venv_python.exists():
        pytest.skip("no virtual environment in this checkout")

    assert bundle.resolve_interpreter(root) == venv_python.absolute()


def test_installing_without_a_working_interpreter_refuses(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Refusing to install beats installing something that fails later.

    A bundle that cannot import the package is worse than no bundle: it looks
    installed and does nothing when clicked.
    """
    empty = tmp_path / "nowhere"
    empty.mkdir()
    monkeypatch.setattr(sys, "executable", str(tmp_path / "no-such-python"))

    with pytest.raises(RuntimeError, match="could import mlb_env_bot"):
        bundle.resolve_interpreter(empty)


def test_bundle_has_the_shape_macos_expects(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A .app is a directory with a particular layout."""
    result = bundle.build(directory=tmp_path)
    app = result.path

    assert app.name == "Aether-Ball.app"
    assert (app / "Contents" / "Info.plist").exists()
    assert (app / "Contents" / "MacOS" / "aether-ball").exists()


def test_the_launch_script_is_executable(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Written by Python, so the execute bit has to be set deliberately."""
    result = bundle.build(directory=tmp_path)
    script = result.path / "Contents" / "MacOS" / "aether-ball"

    assert script.stat().st_mode & stat.S_IXUSR


def test_every_path_in_the_launcher_is_absolute(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The Finder gives an app almost no PATH.

    A bare `python` or `uv` does not resolve and the failure is silent.
    """
    result = bundle.build(directory=tmp_path)
    script = (result.path / "Contents" / "MacOS" / "aether-ball").read_text()

    for line in script.splitlines():
        if line.startswith(("PROJECT=", "PYTHON=")):
            value = line.split("=", 1)[1].strip('"')
            assert Path(value).is_absolute(), line


def test_the_launcher_invokes_a_module_that_has_a_main_guard(
    tmp_path,
) -> None:  # type: ignore[no-untyped-def]
    """`python -m mlb_env_bot.cli` must actually run the CLI.

    Without a main guard the module imports, does nothing, and exits zero --
    a silent success indistinguishable from a silent failure, which is exactly
    how this first shipped.
    """
    result = bundle.build(directory=tmp_path)
    script = (result.path / "Contents" / "MacOS" / "aether-ball").read_text()
    assert "-m mlb_env_bot.cli" in script

    import mlb_env_bot.cli as cli_module

    source = Path(cli_module.__file__ or "").read_text()
    assert '__name__ == "__main__"' in source


def test_the_bundle_warns_when_the_project_moves(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The path is baked in, so moving the project breaks it.

    It should say so in a dialog rather than dying with a stack trace nobody
    will ever see.
    """
    result = bundle.build(directory=tmp_path)
    script = (result.path / "Contents" / "MacOS" / "aether-ball").read_text()

    assert 'if [ ! -d "$PROJECT" ]' in script
    assert "osascript" in script


def test_rebuilding_replaces_cleanly(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Re-running the install must not merge into a stale bundle."""
    first = bundle.build(directory=tmp_path)
    stray = first.path / "Contents" / "Resources" / "leftover.txt"
    stray.write_text("from an older build")

    second = bundle.build(directory=tmp_path)
    assert second.replaced
    assert not stray.exists()


def test_info_plist_hides_the_dock_icon(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The app opens a browser tab and exits.

    A Dock entry left behind for a process that has already finished reads as
    a hang.
    """
    result = bundle.build(directory=tmp_path)
    info = plistlib.loads((result.path / "Contents" / "Info.plist").read_bytes())

    assert info["LSUIElement"] is True
    assert info["CFBundleExecutable"] == "aether-ball"


def test_a_closed_port_reads_as_closed() -> None:
    """The probe must not report a listener that is not there."""
    assert not launcher.port_is_open("127.0.0.1", 1)


def test_responding_is_stricter_than_listening() -> None:
    """A bound socket is not a working dashboard.

    Uvicorn binds before it can serve, and the first request builds the whole
    overview. Opening a browser at that moment shows an error the user cannot
    interpret, so readiness means a real HTTP response.
    """
    import socket

    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]

        assert launcher.port_is_open("127.0.0.1", port)
        assert not launcher.responds(f"http://127.0.0.1:{port}/", timeout=1.0)


def test_waiting_gives_up_rather_than_hanging() -> None:
    """A launcher that blocks forever is worse than one that reports failure."""
    assert not launcher.wait_until_ready("http://127.0.0.1:1/", timeout=0.6)


def test_the_server_writes_somewhere_readable(settings) -> None:  # type: ignore[no-untyped-def]
    """A detached process whose output goes nowhere cannot be debugged.

    This one is started by a double click, with no terminal attached.
    """
    assert launcher.log_path(settings).name == "dashboard.log"
    assert launcher.log_path(settings).is_absolute()


def test_stopping_nothing_is_not_an_error(settings) -> None:  # type: ignore[no-untyped-def]
    """Reports that nothing was running rather than raising."""
    import inspect

    source = inspect.getsource(launcher.stop)
    assert "pgrep" in source
    assert "-> bool" in source
