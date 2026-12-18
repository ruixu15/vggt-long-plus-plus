#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

revision=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
python -m pip install -r requirements.txt \
  'accelerate>=1.0' 'addict>=2.4' 'einops>=0.8' 'omegaconf>=2.3'
python -m pip install --no-deps \
  "depth-anything-3 @ https://codeload.github.com/ByteDance-Seed/Depth-Anything-3/zip/$revision"
