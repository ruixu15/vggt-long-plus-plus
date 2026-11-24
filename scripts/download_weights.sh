#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p weights/Pi3
exec 9<weights
flock 9

download() {
  local target=$1 url=$2 digest=$3
  if [[ -f "$target" ]]; then
    if ! printf '%s  %s\n' "$digest" "$target" | sha256sum --check --status; then
      echo "Checksum mismatch for $target. Move the file aside and rerun." >&2
      return 1
    fi
    return
  fi
  curl --fail --location --retry 3 --continue-at - --output "$target.part" "$url"
  if ! printf '%s  %s\n' "$digest" "$target.part" | sha256sum --check --status; then
    rm -- "$target.part"
    echo "Incomplete or incorrect download for $target. Rerun to retry." >&2
    return 1
  fi
  mv -- "$target.part" "$target"
}

download weights/Pi3/model.safetensors \
  https://huggingface.co/yyfz233/Pi3/resolve/ae722e7039287d0c8fde9f11f197f804f44b510c/model.safetensors \
  33580e4702ac671558aedeab1148fd08118f7ce45bdbeb99f3e3cf340062875d
download weights/dino_salad.ckpt \
  https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt \
  6b3f1720954293e83da6966c5cfcfc6713200d7fefadcca76fc51aeb80b3cada
