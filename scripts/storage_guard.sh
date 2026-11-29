#!/usr/bin/env bash
set -euo pipefail

TARGET="${1:-$(pwd)}"
MIN_FREE_GIB="${GCMG_MIN_FREE_GIB:-100}"
TARGET_REAL="$(readlink -f "$TARGET")"

if [[ ! -d "$TARGET_REAL" ]]; then
  echo "Storage guard error: target directory does not exist: $TARGET_REAL" >&2
  exit 1
fi

if [[ "$TARGET_REAL" == /home/* && "${GCMG_ALLOW_HOME_RUN:-0}" != "1" ]]; then
  echo "Storage guard error: publication reruns must not run under /home." >&2
  echo "Copy the project to /raid29/bing/GCMG_DRP_Server/Task1_Server first." >&2
  exit 1
fi

AVAILABLE_KIB="$(df -Pk "$TARGET_REAL" | awk 'END {print $4}')"
AVAILABLE_GIB=$((AVAILABLE_KIB / 1024 / 1024))
PROJECT_KIB="$(du -sk "$TARGET_REAL" | awk '{print $1}')"
PROJECT_GIB="$(awk -v kib="$PROJECT_KIB" 'BEGIN {printf "%.2f", kib / 1024 / 1024}')"
FILESYSTEM="$(df -PT "$TARGET_REAL" | awk 'END {print $1}')"
MOUNT_POINT="$(df -PT "$TARGET_REAL" | awk 'END {print $7}')"

echo "Storage check:"
echo "  project:       $TARGET_REAL"
echo "  filesystem:    $FILESYSTEM"
echo "  mount point:   $MOUNT_POINT"
echo "  project usage: ${PROJECT_GIB} GiB"
echo "  free space:    ${AVAILABLE_GIB} GiB"
echo "  required free: ${MIN_FREE_GIB} GiB"

if (( AVAILABLE_GIB < MIN_FREE_GIB )); then
  echo "Storage guard error: insufficient free space for the full rerun." >&2
  exit 1
fi

echo "Storage guard passed."
