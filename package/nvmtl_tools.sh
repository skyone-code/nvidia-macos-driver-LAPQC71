#!/bin/bash
# nvmtl_tools.sh install <pkgroot> | remove | backup <backup-dir> | restore <backup-dir>
#
# Installs the optional user-space telemetry tools carried by the package:
#   /Library/NullMoth/tools/{nvmtl-smi,nvidia-smi}
#   /Library/NullMoth/nvml/libnvidia-ml.dylib (+ include/nvml.h)
#   /Library/NullMoth/hud/nvmtl-hud.app
# and the /usr/local links users expect. None of it is a launch daemon or kernel
# extension: skipping or failing this step cannot stop the GPU driver from loading.
set -u
PATH=/usr/bin:/bin:/usr/sbin:/sbin; export PATH
CMD=${1:-}; ARG=${2:-}
DEST=/Library/NullMoth
BINLINKS="/usr/local/bin/nvmtl-smi /usr/local/bin/nvidia-smi"
LIBLINK=/usr/local/lib/libnvidia-ml.dylib

remove_links() {
  for l in $BINLINKS $LIBLINK; do
    [ -L "$l" ] || continue
    tgt=$(readlink "$l" 2>/dev/null || true)
    case "$tgt" in /Library/NullMoth/*) rm -f "$l" || return 1;; esac
  done
  return 0
}

remove_all() {
  remove_links || return 1
  rm -rf "$DEST/tools" "$DEST/nvml" "$DEST/hud" || return 1
  return 0
}

backup() {
  local bk=$1 d
  [ -n "$bk" ] && [ -d "$bk" ] || return 1
  d="$bk/nvmtl-tools"
  mkdir -p "$d" || return 1
  for b in tools nvml hud; do
    [ ! -e "$DEST/$b" ] || ditto "$DEST/$b" "$d/$b" || return 1
  done
  for l in $BINLINKS $LIBLINK; do
    if [ -L "$l" ]; then printf '%s -> %s\n' "$l" "$(readlink "$l")" >> "$d/links"
    elif [ -e "$l" ]; then mkdir -p "$d/files" && cp -p "$l" "$d/files/$(basename "$l")" || return 1
    fi
  done
  return 0
}

restore() {
  local bk=$1 d l tgt
  [ -n "$bk" ] && [ -d "$bk/nvmtl-tools" ] || return 0
  d="$bk/nvmtl-tools"
  remove_all || return 1
  for b in tools nvml hud; do
    [ ! -e "$d/$b" ] || ditto "$d/$b" "$DEST/$b" || return 1
  done
  if [ -f "$d/links" ]; then
    while IFS= read -r line; do
      l=${line%% -> *}; tgt=${line#* -> }
      [ -n "$l" ] && [ -n "$tgt" ] || continue
      mkdir -p "$(dirname "$l")" && ln -sfn "$tgt" "$l" || return 1
    done < "$d/links"
  fi
  if [ -d "$d/files" ]; then
    for f in "$d/files"/*; do
      [ -f "$f" ] || continue
      n=$(basename "$f")
      case "$n" in
        nvmtl-smi|nvidia-smi) mkdir -p /usr/local/bin && cp -p "$f" "/usr/local/bin/$n" || return 1;;
        libnvidia-ml.dylib) mkdir -p /usr/local/lib && cp -p "$f" "$LIBLINK" || return 1;;
      esac
    done
  fi
  return 0
}

install_all() {
  local root=$1 src="$1/Library/NullMoth"
  [ -f "$src/nvml/libnvidia-ml.dylib" ] && [ -x "$src/tools/nvmtl-smi" ] && [ -x "$src/tools/nvidia-smi" ] || {
    echo "nvmtl_tools: package has no telemetry tools; skipped" >&2; return 0;
  }
  [ ! -L "$DEST" ] || { echo "nvmtl_tools: $DEST is a symlink" >&2; return 1; }
  mkdir -p "$DEST" || return 1
  remove_all || return 1
  for b in tools nvml hud; do
    [ ! -d "$src/$b" ] || ditto "$src/$b" "$DEST/$b" || return 1
  done
  chown -R root:wheel "$DEST/tools" "$DEST/nvml" "$DEST/hud" || return 1
  chmod -R go-w "$DEST/tools" "$DEST/nvml" "$DEST/hud" || return 1
  chmod 755 "$DEST/tools/nvmtl-smi" "$DEST/tools/nvidia-smi" "$DEST/nvml/libnvidia-ml.dylib" 2>/dev/null || true
  [ ! -d "$DEST/hud/nvmtl-hud.app" ] || chmod 755 "$DEST/hud/nvmtl-hud.app/Contents/MacOS/nvmtl-hud" || true
  mkdir -p /usr/local/bin /usr/local/lib || return 1
  ln -sfn "$DEST/tools/nvmtl-smi" /usr/local/bin/nvmtl-smi || return 1
  ln -sfn "$DEST/tools/nvidia-smi" /usr/local/bin/nvidia-smi || return 1
  ln -sfn "$DEST/nvml/libnvidia-ml.dylib" "$LIBLINK" || return 1
  return 0
}

case "$CMD" in
  install) install_all "$ARG" || { echo "nvmtl_tools: install failed" >&2; exit 1; };;
  remove)  remove_all || { echo "nvmtl_tools: remove failed" >&2; exit 1; };;
  backup)  backup "$ARG" || { echo "nvmtl_tools: backup failed" >&2; exit 1; };;
  restore) restore "$ARG" || { echo "nvmtl_tools: restore failed" >&2; exit 1; };;
  *) echo "usage: nvmtl_tools.sh install <pkgroot> | remove | backup <bk> | restore <bk>" >&2; exit 2;;
esac