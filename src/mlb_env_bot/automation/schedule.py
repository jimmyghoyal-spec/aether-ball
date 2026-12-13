"""Scheduling the daily run on this machine.

macOS, so launchd. The plist is GENERATED and printed, never installed: a
scheduled job is a persistent change to someone's machine, and the decision to
add one belongs to them. `envbot run install-schedule` writes the file and
tells you the one command to load it.

Timing. The job is set for 09:00 local by default, which is after every game
has finished and its feed has settled, and before the afternoon slate begins.
Running at midnight would catch west-coast games mid-feed; running at noon
would miss the window in which a forecast is still a forecast.
"""

from datetime import datetime
from pathlib import Path

LABEL = "com.mlb-env-bot.daily"

PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>{label}</string>

  <key>ProgramArguments</key>
  <array>
    <string>{uv}</string>
    <string>run</string>
    <string>envbot</string>
    <string>run</string>
    <string>daily</string>
  </array>

  <key>WorkingDirectory</key>
  <string>{project}</string>

  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key><integer>{hour}</integer>
    <key>Minute</key><integer>{minute}</integer>
  </dict>

  <!-- Both streams are kept. A run that fails at 09:00 is only debuggable
       later if whatever it said was written down. -->
  <key>StandardOutPath</key>
  <string>{log_dir}/daily.log</string>
  <key>StandardErrorPath</key>
  <string>{log_dir}/daily.err</string>

  <!-- Not RunAtLoad: loading the job should not kick off a full ingest at
       whatever moment someone happens to install it. -->
  <key>RunAtLoad</key>
  <false/>
</dict>
</plist>
"""


def render_plist(
    project_root: Path,
    *,
    hour: int = 9,
    minute: int = 0,
    uv_path: str = "/opt/homebrew/bin/uv",
    log_dir: Path | None = None,
) -> str:
    """Build the launchd plist for the daily run.

    Args:
        project_root: Directory the job runs in.
        hour: Local hour to run.
        minute: Local minute.
        uv_path: Absolute path to ``uv``. launchd runs with a minimal PATH, so
            a bare command name will not resolve and the job will fail
            silently every morning.
        log_dir: Where to write stdout and stderr.

    Returns:
        The plist text.
    """
    logs = log_dir or (project_root / "data" / "logs")
    return PLIST.format(
        label=LABEL,
        uv=uv_path,
        project=project_root,
        hour=hour,
        minute=minute,
        log_dir=logs,
    )


def plist_path() -> Path:
    """Where launchd expects a user agent to live."""
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def install_instructions(path: Path) -> str:
    """What to run to activate the job, and to check it took."""
    return (
        f"launchctl unload {path} 2>/dev/null; launchctl load {path}\n"
        f"  verify with: launchctl list | grep {LABEL}\n"
        f"  run it now:  launchctl start {LABEL}\n"
        f"  remove with: launchctl unload {path} && rm {path}"
    )


def cron_line(project_root: Path, *, hour: int = 9, minute: int = 0) -> str:
    """The equivalent crontab line, for anyone who prefers cron.

    Included because launchd is macOS-only and this project is meant to be
    readable by someone running it elsewhere.
    """
    stamp = datetime.now().astimezone().tzname() or "local"
    return (
        f"{minute} {hour} * * *  cd {project_root} && "
        f"uv run envbot run daily >> data/logs/daily.log 2>&1"
        f"   # {stamp}"
    )
