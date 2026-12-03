#!/usr/bin/env bash
#
# Build the AI-Agent-OCR macOS desktop app (Apple Silicon) end to end:
#   1. build the Python backend into a standalone PyInstaller executable (onedir)
#   2. stage it (and poppler) as a Tauri resource
#   3. build the React frontend pointed at the local backend (no dev proxy)
#   4. bundle everything into a .dmg (ad-hoc signed; no Apple membership needed)
#
# Usage:  tauri_installer/scripts/build-desktop.sh
# Run from anywhere; paths are resolved relative to the repo.

set -euo pipefail

# --- Resolve paths -----------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALLER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${INSTALLER_DIR}/.." && pwd)"
SRC_TAURI_DIR="${INSTALLER_DIR}/src-tauri"
SPEC_FILE="${INSTALLER_DIR}/ai_agent_ocr_backend.spec"
POPPLER_DIR="${INSTALLER_DIR}/resources/poppler"
PY_DIST_DIR="${REPO_ROOT}/dist/ai_agent_ocr_backend"
STAGE_DIR="${SRC_TAURI_DIR}/backend-dist/ai_agent_ocr_backend"
FRONTEND_DIR="${REPO_ROOT}/frontend"

BACKEND_ORIGIN="http://127.0.0.1:8000"

# Version for the DMG filename, read from tauri.conf.json (falls back to 0.1.0).
APP_VERSION="$(sed -n 's/.*"version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
  "${SRC_TAURI_DIR}/tauri.conf.json" | head -n1)"
APP_VERSION="${APP_VERSION:-0.1.0}"

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mWARN:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

# --- Prerequisite checks -----------------------------------------------------
log "Checking prerequisites"
command -v uv    >/dev/null 2>&1 || die "uv is not installed (https://docs.astral.sh/uv/)"
command -v node  >/dev/null 2>&1 || die "node is not installed"
command -v npm   >/dev/null 2>&1 || die "npm is not installed"
command -v cargo >/dev/null 2>&1 \
  || die "cargo/rustc is not installed (brew install rust, or https://rustup.rs)"

if ! cargo tauri --version >/dev/null 2>&1; then
  die "Tauri CLI not found. Install with: cargo install tauri-cli --version '^2' --locked"
fi

# Ensure the aarch64-apple-darwin target is available. With rustup we can add it
# on demand; a Homebrew-installed Rust has no rustup and builds natively for the
# host arch, so there we just confirm the host is Apple Silicon.
if command -v rustup >/dev/null 2>&1; then
  if ! rustup target list --installed 2>/dev/null | grep -q '^aarch64-apple-darwin$'; then
    warn "rust target aarch64-apple-darwin not installed; attempting to add it"
    rustup target add aarch64-apple-darwin || die "could not add aarch64-apple-darwin target"
  fi
else
  host_arch="$(uname -m)"
  if [ "${host_arch}" != "arm64" ]; then
    die "Homebrew Rust builds for the host arch (${host_arch}), but this build \
targets aarch64-apple-darwin. Build on Apple Silicon, or install rustup and add \
the target: rustup target add aarch64-apple-darwin"
  fi
  log "Using Homebrew Rust (no rustup); building natively for arm64"
fi

# poppler is optional (PDF support only); warn but do not fail if it is unstaged.
# The dir always contains .gitkeep, so check for an actual binary instead.
if [ ! -f "${POPPLER_DIR}/pdftoppm" ]; then
  warn "poppler is not staged in ${POPPLER_DIR}"
  warn "PDF upload will not work in the packaged app until it is staged."
  warn "  brew install poppler && tauri_installer/scripts/stage-poppler.sh"
fi

# --- 1. Build the backend with PyInstaller -----------------------------------
log "Building backend executable with PyInstaller"
cd "${REPO_ROOT}"
# `dev` brings in pyinstaller. The `eval` extra (mlflow/typer and their large
# transitive trees: pyarrow/boto3/temporalio) is deliberately NOT installed so it
# never ends up in the bundle; --exact prunes it if a prior sync left it behind.
uv sync --exact --extra dev
rm -rf "${REPO_ROOT}/build" "${PY_DIST_DIR}"
uv run pyinstaller --noconfirm --clean --distpath "${REPO_ROOT}/dist" "${SPEC_FILE}"

[ -x "${PY_DIST_DIR}/ai_agent_ocr_backend" ] \
  || die "PyInstaller did not produce ${PY_DIST_DIR}/ai_agent_ocr_backend"

# --- 1b. Copy poppler into the onedir AFTER PyInstaller ----------------------
# poppler must NOT go through PyInstaller (see the note in the .spec): its Mach-O
# fix-up pass rewrites the staged @loader_path wiring to @rpath/_internal and
# hoists dylibs, which collides with older copies of the same libs (libharfbuzz)
# that the Python stack drops into _internal/. Copying the self-contained tree in
# here, after PyInstaller is done, keeps its load commands untouched and its
# dylibs isolated under resources/poppler/. backend_entry.py resolves this exact
# path (_MEIPASS/resources/poppler = _internal/resources/poppler) and exports it
# as POPPLER_PATH for pdf2image.
if [ -f "${POPPLER_DIR}/pdftoppm" ]; then
  log "Copying bundled poppler into the backend (post-PyInstaller)"
  POPPLER_DEST="${PY_DIST_DIR}/_internal/resources/poppler"
  rm -rf "${POPPLER_DEST}"
  mkdir -p "${POPPLER_DEST}"
  # -R preserves the files as-is; -p keeps exec bits. Skip the .gitkeep marker.
  for f in "${POPPLER_DIR}"/*; do
    [ "$(basename "${f}")" = ".gitkeep" ] && continue
    cp -Rp "${f}" "${POPPLER_DEST}/"
  done
  # Homebrew ships these read-only (0555). Tauri's bundler re-signs every Mach-O
  # resource and needs write access to do so; on a read-only file it errors
  # ("Permission denied") and can silently drop the file from the .app (this is how
  # pdfinfo went missing while pdftoppm/pdftocairo survived). Make them writable.
  chmod -R u+w "${POPPLER_DEST}"
  # Sanity-check each executable pdf2image invokes: self-contained (no @rpath /
  # Homebrew leaks) AND actually loads under a minimal, Finder-like environment
  # (no Homebrew on PATH) -- the exact condition that was crashing the packaged
  # app. A dyld load failure exits 134 (SIGABRT), so a non-zero exit fails here.
  for bin in pdftoppm pdftocairo pdfinfo; do
    [ -f "${POPPLER_DEST}/${bin}" ] \
      || die "Bundled poppler is missing ${bin}; rerun stage-poppler.sh"
    if otool -L "${POPPLER_DEST}/${bin}" | sed -n '2,$p' | awk '{print $1}' \
        | grep -Eq '^(@rpath|/opt/homebrew|/usr/local)'; then
      die "Bundled ${bin} has non-self-contained deps; rerun stage-poppler.sh"
    fi
    if ! env -i PATH=/usr/bin:/bin:/usr/sbin:/sbin \
        "${POPPLER_DEST}/${bin}" -v >/dev/null 2>&1; then
      die "Bundled ${bin} fails to load under a minimal environment"
    fi
  done
  log "poppler copied and verified self-contained (pdftoppm, pdftocairo, pdfinfo)"
else
  warn "poppler not staged; PDF upload will not work in the packaged app"
fi

# --- 2. Stage the onedir payload as a Tauri resource -------------------------
log "Staging backend into Tauri resources"
rm -rf "${SRC_TAURI_DIR}/backend-dist"
# Also drop Tauri's cached copy of a previous backend-dist under target/, so the
# bundler re-copies fresh from this staging dir instead of reusing stale (and
# possibly read-only) files from an earlier run.
rm -rf "${SRC_TAURI_DIR}/target/aarch64-apple-darwin/release/backend-dist"
mkdir -p "${SRC_TAURI_DIR}/backend-dist"
cp -R "${PY_DIST_DIR}" "${STAGE_DIR}"
# Tauri's bundler re-signs every Mach-O resource in place and needs write access;
# Homebrew's poppler binaries (and some copied dylibs) are read-only (0555), which
# makes the bundler fail with "Permission denied" and can silently drop a resource
# from the .app. Make the whole staged tree writable so signing always succeeds.
chmod -R u+w "${STAGE_DIR}"

# --- 3. Build the frontend (production: talk to the local backend) ------------
log "Building frontend"
cd "${FRONTEND_DIR}"
npm install
# Long agent timeout: a multi-page PDF extraction can run ~1 min/page with a local
# model, far past the dev default. Give the packaged app 45 minutes before it aborts
# the request (the backend has no request timeout and runs to completion regardless).
VITE_AGENT_TIMEOUT_SECONDS="${VITE_AGENT_TIMEOUT_SECONDS:-2700}" \
  VITE_API_BASE="${BACKEND_ORIGIN}" npm run build
[ -f "${FRONTEND_DIR}/dist/index.html" ] || die "frontend build did not produce dist/index.html"

# --- 4. Build the .app with Tauri --------------------------------------------
# Only the app bundle is produced here. We deliberately skip Tauri's own DMG
# step: it drives Finder via AppleScript to style the DMG window, which times out
# (-1712) in non-interactive / restricted-automation sessions. We package the DMG
# ourselves with hdiutil below (plain window, fully functional installer).
log "Building desktop app bundle (.app)"
cd "${SRC_TAURI_DIR}"
cargo tauri build --target aarch64-apple-darwin --bundles app

BUNDLE_DIR="${SRC_TAURI_DIR}/target/aarch64-apple-darwin/release/bundle"
APP_PATH="$(find "${BUNDLE_DIR}/macos" -maxdepth 1 -name '*.app' 2>/dev/null | head -n1 || true)"
[ -n "${APP_PATH}" ] && [ -d "${APP_PATH}" ] \
  || die "Tauri did not produce an .app under ${BUNDLE_DIR}/macos"

# --- 5. Package the DMG with hdiutil -----------------------------------------
log "Packaging DMG"
APP_NAME="$(basename "${APP_PATH}" .app)"
DMG_DIR="${BUNDLE_DIR}/dmg"
DMG_PATH="${DMG_DIR}/${APP_NAME}_${APP_VERSION}_aarch64.dmg"
mkdir -p "${DMG_DIR}"
rm -f "${DMG_PATH}"

STAGE="$(mktemp -d)"
cp -R "${APP_PATH}" "${STAGE}/"
ln -s /Applications "${STAGE}/Applications"
hdiutil create -volname "${APP_NAME}" -srcfolder "${STAGE}" -ov -format UDZO "${DMG_PATH}" >/dev/null
rm -rf "${STAGE}"

# --- Copy the DMG to the repo root for easy access ---------------------------
# The canonical artifact stays under target/ (gitignored); this copy is just a
# convenience so it is easy to find. It is overwritten on each build.
ROOT_DMG="${REPO_ROOT}/$(basename "${DMG_PATH}")"
if [ -f "${DMG_PATH}" ]; then
  cp -f "${DMG_PATH}" "${ROOT_DMG}"
fi

# --- Report the DMG location -------------------------------------------------
if [ -f "${DMG_PATH}" ]; then
  log "Build complete."
  printf '\033[1;32mDMG created at:\033[0m %s\n' "${DMG_PATH}"
  printf '\033[1;32mCopied to repo root:\033[0m %s\n' "${ROOT_DMG}"
else
  die "DMG packaging failed; no file at ${DMG_PATH}"
fi
