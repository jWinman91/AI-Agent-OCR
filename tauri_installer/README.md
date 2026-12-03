# AI-Agent-OCR Desktop (Tauri)

A [Tauri 2](https://tauri.app) desktop wrapper around the existing AI-Agent-OCR
React frontend and FastAPI backend. It bundles the backend as a standalone
executable (via PyInstaller) and starts/stops it automatically, so end users do
**not** need Python installed.

Ollama remains an **external** dependency: the app reuses the existing in-app
Ollama status check and model download, but the user still installs and runs
Ollama themselves.

Target platform for v1: **macOS on Apple Silicon** (`aarch64-apple-darwin`).
The code is written with Linux/Windows support in mind but only macOS is wired
up today.

---

## How it works

- The React build (`frontend/dist`) is loaded into a Tauri webview.
- On startup the Rust host spawns the bundled backend, passing it the OS
  application-data directory (`AI_AGENT_OCR_APP_DATA`) and `--port 8000`.
- The host polls `http://127.0.0.1:8000/ollama/dependency-status/` and only
  reveals the window once the backend answers, so the user never sees a blank
  page.
- When the app quits, the host kills the backend process.
- `backend_entry.py` (the PyInstaller entrypoint) sets the working directory to
  the app-data dir. Because every mutable path in the backend is relative to the
  working directory, this single step relocates **all** persistent and working
  data out of the read-only app bundle:
  - `config.db` → `<app-data>/config.db` (persists across restarts)
  - `data/`, `plots/`, `images/`, `texts/` → under `<app-data>/`
    (working dirs; emptied on each launch by design)
- Read-only bundled config (`agents.yaml`, `available_models.yaml`) is loaded by
  absolute path and is unaffected.

### Application-data location

| OS | Path |
|----|------|
| macOS | `~/Library/Application Support/com.aiagentocr.desktop/` |

`config.db` lives at the root of that directory and survives restarts. Delete it
to reset all agent configuration to defaults.

---

## Build the installer — step by step

This is the complete sequence to go from a clean machine to a `.dmg`. Run every
command **from the repository root** unless noted. Each step is idempotent, so
it is safe to re-run the whole thing.

> Requirements for the build machine: **macOS on Apple Silicon** and
> [Homebrew](https://brew.sh). End users only need macOS 11+ (Apple Silicon) and
> Ollama — not any of the build tools below.

### Step 1 — Install the build tools (one-time)

```bash
# Rust + Cargo (Homebrew build; the build script auto-detects this and builds
# natively for arm64 — no rustup needed)
brew install rust

# Tauri CLI v2 (compiles from source; takes a few minutes)
cargo install tauri-cli --version '^2' --locked

# Node.js + npm (frontend build) and uv (Python env + PyInstaller)
brew install node uv

# poppler (its binaries get bundled so PDF upload works with no user setup)
brew install poppler
```

Verify the three that are easy to miss:

```bash
cargo --version          # e.g. cargo 1.x (Homebrew)
cargo tauri --version    # e.g. tauri-cli 2.x
node --version           # e.g. v22+ or v24+
```

> Prefer `rustup` instead of `brew install rust`? Install it from
> <https://rustup.rs>, then `rustup target add aarch64-apple-darwin`. The build
> script detects either setup automatically.

### Step 2 — Stage poppler (one-time per machine)

`pdf2image` shells out to poppler's `pdftoppm`/`pdftocairo` (to render pages) and
`pdfinfo` (to read the page count first) at runtime. This script copies those
three binaries plus the full recursive closure of dylibs they depend on, rewrites
every load path to `@loader_path`, ad-hoc re-signs them, and verifies nothing
still points at Homebrew — so the result runs on machines without Homebrew:

```bash
tauri_installer/scripts/stage-poppler.sh
```

The staged payload (~20 MB) lands in `tauri_installer/resources/poppler/` (it is
gitignored, so regenerate it on each build machine). It uses only macOS built-ins
(`otool`, `install_name_tool`). If you skip this step the app still builds and
runs, but PDF upload fails until the user installs poppler themselves.

### Step 3 — Build the DMG

```bash
tauri_installer/scripts/build-desktop.sh
```

That single script does everything and stops on the first error:

1. checks prerequisites (uv, node, npm, cargo, Tauri CLI, arm64 host);
2. builds the backend into a standalone executable with PyInstaller;
3. stages it (and poppler) as a Tauri resource;
4. builds the React frontend pointed at the local backend (`VITE_API_BASE`);
5. builds the `.app` with Tauri and packages the `.dmg` with `hdiutil`.

On success it prints the exact path, e.g.:

```
==> Build complete.
DMG created at: tauri_installer/src-tauri/target/aarch64-apple-darwin/release/bundle/dmg/AI-Agent-OCR_0.1.0_aarch64.dmg
```

The first run takes a while — PyInstaller collects the full scientific Python
stack and Cargo compiles Tauri from scratch. Later runs are much faster (both are
cached). The resulting DMG is ~500 MB because the entire Python runtime and
analysis stack are bundled.

> **Why `hdiutil` and not Tauri's own DMG step?** Tauri's bundler styles the DMG
> window by driving Finder over AppleScript, which times out (`-1712`) in
> non-interactive or restricted-automation sessions. The script builds only the
> `.app` with Tauri (`--bundles app`) and then packages a plain, fully functional
> DMG with `hdiutil`, so the build never depends on Finder.

---

## Development

Runs the frontend dev server (with its Vite proxy to the backend) inside the
Tauri window. In this mode the backend is **not** bundled — run it yourself:

```bash
# Terminal 1 — backend
cd backend && uv run python app.py

# Terminal 2 — Tauri dev (serves frontend on :5173, loads it in the window)
cd tauri_installer/src-tauri && cargo tauri dev
```

In dev, `VITE_API_BASE` is empty, so the frontend uses relative `/api/*` URLs and
the Vite proxy (`frontend/vite.config.ts`) forwards them to `127.0.0.1:8000`.

---

## Installation

1. Open the generated `.dmg` and drag **AI-Agent-OCR** to Applications.
2. The app is **ad-hoc signed** (no paid Apple Developer account, no
   notarization). On first launch macOS Gatekeeper will block it. To open it:
   **right-click the app → Open → Open**, or run
   `xattr -dr com.apple.quarantine /Applications/AI-Agent-OCR.app`.
3. Make sure Ollama is running. The app checks dependency status on startup and
   offers to download the required model if it is missing.

**Window behavior:** closing the window quits the app (the backend is stopped
too). Relaunching from the Dock/Applications does a fresh start, so you will see
"Preparing your workspace" again for a few seconds while the backend boots.

---

## Troubleshooting

### Build-time

**`cargo/rustc is not installed`.**
Install Rust (`brew install rust`) and re-open the terminal so `cargo` is on
`PATH`. See Step 1 above.

**`Tauri CLI not found`.**
`cargo install tauri-cli --version '^2' --locked` (compiles from source — give it
a few minutes).

**The build fails at the DMG step with a Finder timeout (`-1712`).**
This only happens if you run `cargo tauri build` directly instead of the provided
script. Use `tauri_installer/scripts/build-desktop.sh` — it packages the DMG with
`hdiutil` and never touches Finder. (Details in the "Why hdiutil" note above.)

**PyInstaller finishes but the packaged backend won't start** (see the app's logs
via the terminal-launch command below). This is almost always a dynamically
imported module PyInstaller missed. Add it to `hiddenimports` in
`tauri_installer/ai_agent_ocr_backend.spec` and rebuild. The `WARNING: ... No
module named 'torch'/'prefect'` lines during the build are harmless (optional
integrations we don't use).

### Runtime

**See the app's logs.**
The backend's stdout/stderr is inherited by the app process, so launch the app
from a terminal to watch it start:

```bash
/Applications/AI-Agent-OCR.app/Contents/MacOS/ai-agent-ocr-desktop
```

**The window stays hidden / never appears.**
The host waits up to 120s for the backend to answer before showing the window.
The most common cause is **port 8000 already in use** (v1 uses a fixed port).
Free the port (`lsof -i :8000`) and relaunch. Use the terminal-launch command
above to see why the backend did not come up.

**"Cannot reach Ollama" on startup.**
Ollama is external — start it (`ollama serve` or the Ollama app). Then click
"Check again". The required model name comes from the orchestrator config.

**PDF upload fails but images work** (frontend shows "Cannot reach the service").
The backend crashes in `pdf2image` and drops the connection. Causes, in order:
- poppler was not staged before the build. Stage it (see above) and rebuild.
- poppler's binaries are not self-contained in the bundle. They must live under
  `_internal/resources/poppler/` with `@loader_path` load commands, copied in by
  `build-desktop.sh` **after** PyInstaller (not via the `.spec`). If PyInstaller
  processes them, it rewrites `@loader_path`→`@rpath`+`_internal` and hoists
  dylibs, which then collide with older copies the Python stack puts in
  `_internal/` (e.g. `libharfbuzz`), aborting `pdftoppm` at load time.
- `pdfinfo` is missing from the staged set (`pdf2image` calls it for the page
  count). `stage-poppler.sh` bundles `pdftoppm`, `pdftocairo` and `pdfinfo`.

`build-desktop.sh` guards against all three: it fails the build if any of the
three binaries is missing, has non-`@loader_path` deps, or cannot load under a
minimal (Homebrew-free) environment. To debug by hand, run one under a stripped
PATH — a dyld abort exits 134:
```bash
env -i PATH=/usr/bin:/bin ".../_internal/resources/poppler/pdftoppm" -v
```

**My config/edits disappeared after an update.**
Config lives in `~/Library/Application Support/com.aiagentocr.desktop/config.db`
and is independent of the app bundle, so it survives app updates. The `data/`,
`plots/`, `images/`, `texts/` subdirectories are working scratch space and are
cleared on every launch by design.

**Reset everything.**
Quit the app and delete
`~/Library/Application Support/com.aiagentocr.desktop/` (or just `config.db` to
reset only the agent configuration).

**A backend process is left running after quitting.**
It shouldn't be — the host kills it on exit. If you find one:
`pkill -f ai_agent_ocr_backend`. Please report it.

---

## Layout

```
tauri_installer/
├── README.md                     # this file
├── backend_entry.py              # PyInstaller entrypoint (relocates data to app-data)
├── ai_agent_ocr_backend.spec     # PyInstaller build spec (onedir)
├── scripts/
│   ├── build-desktop.sh          # full build → .dmg
│   └── stage-poppler.sh          # stage a self-contained poppler (Step 2)
├── resources/poppler/            # staged poppler binaries (gitignored; Step 2 fills it)
└── src-tauri/                    # Tauri Rust host (spawn/kill backend, readiness poll)
```

### Existing files touched outside this directory

| File | Change | Why |
|------|--------|-----|
| `backend/app.py` | Added `CORSMiddleware` | The webview origin (`tauri://localhost`) calling `127.0.0.1:8000` is cross-origin. |
| `frontend/src/api.ts` | Added an `apiUrl()` base-URL helper | Production has no Vite proxy; calls must target the backend origin. Dev behavior unchanged. |
| `pyproject.toml` | Added `pyinstaller` (dev) and the arm64 build environment | Needed to build the native sidecar. |

Everything else lives under `tauri_installer/`.
