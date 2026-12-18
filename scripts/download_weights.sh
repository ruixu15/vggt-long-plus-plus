#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
owner=yyfz233
case "${1:-pi3}" in
  pi3)
    model=Pi3
    revision=ae722e7039287d0c8fde9f11f197f804f44b510c
    weight_sha256=33580e4702ac671558aedeab1148fd08118f7ce45bdbeb99f3e3cf340062875d
    ;;
  pi4)
    model=Pi4
    revision=85d14bbed019398a5841af5b1cec54fae1f5ca9e
    weight_sha256=fefacac1fb3d23d33c628c41f40d3ce3be98ca064c271948371805db7b5a0e69
    ;;
  da3)
    owner=depth-anything
    model=DA3NESTED-GIANT-LARGE-1.1
    revision=b2359bdf726fb44ef62acca04d629dcf158053e7
    weight_sha256=8ebe871a022ed58d2fc8fdfb2ebdb31d57b60fe39611c849095851a7b7c6020c
    ;;
  *) echo "Usage: $0 [pi3|pi4|da3]" >&2; exit 2 ;;
esac
mkdir -p "weights/$model"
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

download "weights/$model/model.safetensors" \
  "https://huggingface.co/$owner/$model/resolve/$revision/model.safetensors" \
  "$weight_sha256"
download weights/dino_salad.ckpt \
  https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt \
  6b3f1720954293e83da6966c5cfcfc6713200d7fefadcca76fc51aeb80b3cada
