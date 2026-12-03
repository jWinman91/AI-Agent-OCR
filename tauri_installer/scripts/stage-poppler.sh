#!/usr/bin/env bash
#
# Stage a self-contained poppler into tauri_installer/resources/poppler/ so the
# packaged app can render PDFs without Homebrew installed on the user's machine.
#
# It copies pdftoppm/pdftocairo plus the full recursive closure of non-system
# dylibs they depend on, then rewrites every install name / load command to
# @loader_path so the binaries find their libraries as siblings at runtime.
#
# Uses only macOS built-ins (otool, install_name_tool). Re-runnable (idempotent:
# it clears and repopulates the staging dir).
#
# Usage:  tauri_installer/scripts/stage-poppler.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALLER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEST="${INSTALLER_DIR}/resources/poppler"

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

command -v brew            >/dev/null 2>&1 || die "Homebrew is required"
command -v otool           >/dev/null 2>&1 || die "otool not found (install Xcode CLT)"
command -v install_name_tool >/dev/null 2>&1 || die "install_name_tool not found (install Xcode CLT)"

PP_PREFIX="$(brew --prefix poppler 2>/dev/null || true)"
[ -n "${PP_PREFIX}" ] && [ -x "${PP_PREFIX}/bin/pdftoppm" ] \
  || die "poppler not installed. Run: brew install poppler"

log "Staging poppler from ${PP_PREFIX} into ${DEST}"
rm -rf "${DEST}"
mkdir -p "${DEST}"

# Keep the .gitkeep so the (otherwise empty) dir stays tracked when unstaged.
: > "${DEST}/.gitkeep"

# Copy the executables pdf2image invokes: pdftoppm/pdftocairo render pages, and
# pdfinfo is used to get the page count before rendering (convert_from_* calls it
# first). All three must be present, or pdf2image raises PDFInfoNotInstalledError.
cp "${PP_PREFIX}/bin/pdftoppm"   "${DEST}/"
cp "${PP_PREFIX}/bin/pdftocairo" "${DEST}/"
cp "${PP_PREFIX}/bin/pdfinfo"    "${DEST}/"
# Homebrew ships these 0555 (read-only). install_name_tool (below) and Tauri's
# bundler (which re-signs Mach-O resources) both need write access, so make the
# executables writable; the dylib copy loop already does this for libraries.
chmod u+w "${DEST}/pdftoppm" "${DEST}/pdftocairo" "${DEST}/pdfinfo"

# --- Recursively gather the dylib closure ------------------------------------
# A path is "bundleable" if it is not a system library. We resolve @rpath/… and
# relative names against the Homebrew lib tree.
is_system() {
  case "$1" in
    /usr/lib/*|/System/*) return 0 ;;
    *) return 1 ;;
  esac
}

BREW_PREFIX="$(brew --prefix 2>/dev/null || echo /opt/homebrew)"

# Find a dylib by basename anywhere under the Homebrew tree (handles @rpath deps
# that live in sibling formula dirs, e.g. brotli, webp/sharpyuv).
find_in_brew() {
  local base="$1" hit
  # -L follows the opt/* symlinks into Cellar; also search Cellar directly for
  # keg-only libs that are not linked into opt/ or lib/.
  hit="$(find -L "${BREW_PREFIX}/opt" "${BREW_PREFIX}/lib" "${BREW_PREFIX}/Cellar" \
    -name "${base}" -type f 2>/dev/null | head -n1)"
  printf '%s' "${hit}"
}

# Resolve a raw dependency string to an absolute source path, or empty if system.
resolve_dep() {
  local dep="$1" base
  case "${dep}" in
    @rpath/*)
      base="${dep#@rpath/}"
      if [ -f "${PP_PREFIX}/lib/${base}" ]; then
        printf '%s\n' "${PP_PREFIX}/lib/${base}"
      else
        find_in_brew "${base}"
      fi
      ;;
    @loader_path/*|@executable_path/*) printf '' ;;  # already-relative, skip
    /*)         is_system "${dep}" && printf '' || printf '%s\n' "${dep}" ;;
    *)          printf '%s\n' "${PP_PREFIX}/lib/${dep}" ;;
  esac
}

# bash 3.2 (macOS system bash) has no associative arrays; track seen basenames
# in a newline-delimited string, matched with exact-line grep.
SEEN=""
seen() { printf '%s' "${SEEN}" | grep -qxF "$1"; }

QUEUE=("${DEST}/pdftoppm" "${DEST}/pdftocairo" "${DEST}/pdfinfo")

while [ "${#QUEUE[@]}" -gt 0 ]; do
  current="${QUEUE[0]}"
  QUEUE=("${QUEUE[@]:1}")

  while IFS= read -r dep; do
    [ -z "${dep}" ] && continue
    src="$(resolve_dep "${dep}")"
    [ -z "${src}" ] && continue
    [ -f "${src}" ] || continue
    base="$(basename "${src}")"
    if ! seen "${base}"; then
      SEEN="${SEEN}${base}
"
      cp -f "${src}" "${DEST}/${base}"
      chmod u+w "${DEST}/${base}"
      QUEUE+=("${DEST}/${base}")
    fi
  done < <(otool -L "${current}" | sed -n '2,$p' | awk '{print $1}')
done

log "Bundled $(ls "${DEST}"/*.dylib 2>/dev/null | wc -l | tr -d ' ') dylibs"

# --- Rewrite install names and load commands to @loader_path -----------------
# For each bundled dylib, set its own id to @loader_path/<name>, and for every
# file (binaries + dylibs), repoint each bundled dependency to @loader_path.
for lib in "${DEST}"/*.dylib; do
  [ -e "${lib}" ] || continue
  install_name_tool -id "@loader_path/$(basename "${lib}")" "${lib}" 2>/dev/null || true
done

for f in "${DEST}/pdftoppm" "${DEST}/pdftocairo" "${DEST}/pdfinfo" "${DEST}"/*.dylib; do
  [ -e "${f}" ] || continue
  while IFS= read -r dep; do
    [ -z "${dep}" ] && continue
    base="$(basename "${dep}")"
    if seen "${base}"; then
      install_name_tool -change "${dep}" "@loader_path/${base}" "${f}" 2>/dev/null || true
    fi
  done < <(otool -L "${f}" | sed -n '2,$p' | awk '{print $1}')
  # Ad-hoc re-sign after editing load commands (required on Apple Silicon).
  codesign --force --sign - "${f}" 2>/dev/null || true
done

# --- Verify no un-bundled Homebrew paths remain ------------------------------
log "Verifying self-containment"
leaks=0
for f in "${DEST}/pdftoppm" "${DEST}/pdftocairo" "${DEST}/pdfinfo" "${DEST}"/*.dylib; do
  [ -e "${f}" ] || continue
  if otool -L "${f}" | sed -n '2,$p' | awk '{print $1}' \
      | grep -Eq '^(/opt/homebrew|/usr/local|@rpath)'; then
    printf '\033[1;33m  unresolved deps in %s:\033[0m\n' "$(basename "${f}")" >&2
    otool -L "${f}" | sed -n '2,$p' | awk '{print $1}' \
      | grep -E '^(/opt/homebrew|/usr/local|@rpath)' | sed 's/^/    /' >&2
    leaks=1
  fi
done

if [ "${leaks}" -eq 0 ]; then
  log "poppler staged and self-contained at ${DEST}"
else
  die "Some dependencies could not be bundled (see above). PDF support may not work on machines without Homebrew."
fi
