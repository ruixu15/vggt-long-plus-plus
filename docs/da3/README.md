# VGGT-Long++ (DA3)

## Setup

Install the [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) dependencies in a Python 3.12 environment and download the DA3 and SALAD weights.

```bash
bash scripts/install_da3.sh
bash scripts/download_weights.sh da3
```

## Usage

The [DA3 configuration](../../vggt_long_plus_plus/configs/models/da3.yaml) enables online adaptation and gradient checkpointing by default.

```bash
vggt-long-plus-plus --images /path/to/images \
    --config configs/models/da3.yaml --output outputs/my-sequence-da3
```

## Evaluation

**Trajectory accuracy with uncalibrated monocular RGB.** ATE RMSE (m, ↓) after one Sim(3) alignment per sequence. **Bold** marks the best result per column. [Evaluation instructions](../../README.md#4-evaluation)

**KITTI Odometry** · 11 sequences

| Method | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VGGT-Long&nbsp;(DA3) | 5.13 | 78.76 | 35.64 | 5.38 | 3.18 | 3.04 | 2.83 | **2.32** | 26.55 | 8.86 | 13.42 | 16.83 |
| VGGT-Long++&nbsp;(DA3) w/o&nbsp;Adapt | 6.80 | 37.76 | 30.37 | **3.39** | 1.90 | **2.83** | 3.41 | 2.37 | 38.62 | 9.44 | 9.04 | 13.27 |
| **VGGT-Long++&nbsp;(DA3)** | **4.81** | **26.84** | **28.29** | 4.13 | **1.60** | 2.87 | **2.66** | 2.47 | **20.85** | **8.17** | **7.57** | **10.02** |

The VGGT-Long (DA3) results are from [our paper](https://arxiv.org/abs/2611.41137).
