#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

clone_if_missing() {
  local path="$1"
  local remote="$2"
  if [[ -d "$ROOT/$path/.git" ]]; then
    printf '%s already present\n' "$path"
    return
  fi
  if [[ -e "$ROOT/$path" ]]; then
    printf 'Refusing to replace existing non-repository path: %s\n' "$ROOT/$path" >&2
    return 1
  fi
  git clone "$remote" "$ROOT/$path"
}

clone_if_missing "colmap-trellis" "https://github.com/benjamincwhite99/colmap-trellis.git"
clone_if_missing "trellis2-vram-test" "https://github.com/benjamincwhite99/trellis2-vram-test.git"
clone_if_missing "vggt-dsine-refiner" "https://github.com/benjamincwhite99/vggt-dsine-refiner.git"

printf 'Workspace repositories are present under %s\n' "$ROOT"
