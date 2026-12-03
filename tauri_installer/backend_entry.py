"""PyInstaller entrypoint for the AI-Agent-OCR backend, bundled as a Tauri sidecar.

This wrapper deliberately does NOT run ``backend/app.py``'s ``__main__`` block, so
the ``os.chdir(backend/)`` there (which anchors cwd to the read-only bundle) never
fires. Instead it points cwd at the OS application-data directory, which is where
all of the backend's cwd-relative mutable paths must live:

* ``config.db`` -- hardcoded relative in ``config_builder.py`` and
  ``sqlite_db_handler.py``; resolves to ``<app-data>/config.db`` and persists
  across restarts (it is outside the dirs ``FileManager.clean_up()`` wipes).
* ``data/``, ``plots/``, ``images/``, ``texts/`` -- ephemeral working dirs,
  recreated under ``<app-data>`` and cleared on each start by design.
* the yfinance writer's bare ``Path("data")`` -- also lands under ``<app-data>``.

Read-only bundled config (``agents.yaml``, ``available_models.yaml``) is resolved
via ``__file__``-absolute paths inside the backend code, so it is unaffected by cwd.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# pydantic-ai pulls in logfire, which at import time monkey-patches pydantic's
# schema validator and calls inspect.getsource() on pydantic internals. In a
# PyInstaller bundle the Python *source* is not shipped (only bytecode), so that
# call raises "OSError: could not get source code" and crashes the backend before
# it can start. Disabling pydantic plugins stops logfire's patch from ever running
# (we don't use logfire). This must be set before any pydantic/fastapi import.
os.environ.setdefault("PYDANTIC_DISABLE_PLUGINS", "1")


def _bundle_root() -> Path:
    """Directory that holds the bundled ``backend/`` and ``resources/`` trees.

    Under PyInstaller (onedir) this is the extraction root (``sys._MEIPASS``);
    when run from source it is this file's directory.
    """
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    return Path(__file__).resolve().parent


def _resolve_app_data_dir() -> Path:
    """Resolve the writable application-data directory.

    Tauri passes it via ``AI_AGENT_OCR_APP_DATA``. When the wrapper is run
    outside Tauri (e.g. manual testing) fall back to the macOS convention.
    """
    env_dir = os.environ.get("AI_AGENT_OCR_APP_DATA")
    if env_dir:
        return Path(env_dir).expanduser()

    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "com.aiagentocr.desktop"


def _prepare_environment(bundle_root: Path, app_data_dir: Path) -> None:
    """Make the backend importable, locate poppler, and anchor cwd to app-data."""
    backend_dir = bundle_root / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

    # pdf2image shells out to pdftoppm/pdftocairo. Point it at the bundled poppler
    # explicitly via POPPLER_PATH (read by the preprocessor) rather than relying on
    # PATH: a Finder-launched app gets a minimal PATH without Homebrew, so without
    # this it would either find nothing or fall back to a system poppler. We still
    # prepend the dir to PATH as a belt-and-suspenders fallback.
    poppler_dir = bundle_root / "resources" / "poppler"
    if poppler_dir.is_dir():
        os.environ["POPPLER_PATH"] = str(poppler_dir)
        os.environ["PATH"] = os.pathsep.join(
            [str(poppler_dir), os.environ.get("PATH", "")]
        )

    app_data_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("data", "plots", "images", "texts"):
        (app_data_dir / sub).mkdir(parents=True, exist_ok=True)

    # cwd is the single lever that relocates every cwd-relative backend path
    # (config.db + the four working dirs + yfinance's Path("data")).
    os.chdir(app_data_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Agent-OCR backend sidecar")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    args = parser.parse_args()

    bundle_root = _bundle_root()
    app_data_dir = _resolve_app_data_dir()
    _prepare_environment(bundle_root, app_data_dir)

    # Imported only after sys.path/cwd are set up.
    from app import AiAgentOcrApp  # type: ignore[import-not-found]

    agent_config_path = bundle_root / "backend" / "configs" / "agents.yaml"

    application = AiAgentOcrApp(
        ip=args.ip,
        port=args.port,
        data_dir=Path("data"),
        output_dir=Path("plots"),
        image_dir=Path("images"),
        agent_config_path=agent_config_path,
    )
    application.run()


if __name__ == "__main__":
    main()
