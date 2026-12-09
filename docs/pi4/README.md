# π⁴ Reconstruction

VGGT-Long++ supports π⁴ as an optional reconstruction backbone. It uses the metric scale predicted for each chunk as a prior in scale-wise graph optimization. Support for camera-guided online adaptation and the π⁴ motion branch is left for future work.

## Setup

From the repository root, install the π⁴ dependencies in a separate environment. This setup uses PyTorch 2.12.1 with CUDA 12.6.

```bash
conda create -n vggt-long-plus-plus-pi4 python=3.12 -y
conda activate vggt-long-plus-plus-pi4
pip install -r requirements/pi4.txt
bash scripts/download_weights.sh pi4
```

## Usage

```bash
vggt-long-plus-plus --images /path/to/images \
    --config configs/models/pi4.yaml --output outputs/my-sequence-pi4
```

The π⁴ config sets `alignment.scale.prior_weight` to 1/3. Use the same config with `--benchmark` to run a benchmark sequence. [π⁴ config](../../vggt_long_plus_plus/configs/models/pi4.yaml) · [Evaluation](../../README.md#4-evaluation)

## Evaluation

**Trajectory accuracy on KITTI Odometry.** ATE RMSE (m, ↓). Best and second-best per column in **bold** and <ins>underline</ins>, respectively. Adapt. denotes camera-guided online adaptation.

| Method | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | Mean | w&#8288;/&#8288;o&nbsp;01 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VGGT&#8288;-&#8288;Long&nbsp;(DA3) | 5.13 | 78.76 | 35.64 | 5.38 | 3.18 | 3.04 | 2.83 | 2.32 | 26.55 | 8.86 | 13.42 | 16.83 | 10.64 |
| Glob3R | **2.77** | 53.12 | 30.10 | <ins>1.53</ins> | 0.75 | 2.80 | 2.67 | 1.77 | 32.76 | **5.51** | 11.51 | 13.21 | 9.22 |
| ABot&#8288;-&#8288;Recon&nbsp;+&nbsp;LC | 11.70 | **21.55** | 39.00 | 4.38 | 2.93 | 6.00 | 8.70 | **1.65** | <ins>22.30</ins> | 13.99 | 16.17 | 13.49 | 12.68 |
| AMB3R-SLAM | 3.67 | 55.91 | 31.55 | 4.80 | 2.04 | <ins>2.68</ins> | 3.33 | 1.73 | 23.56 | 9.03 | <ins>5.96</ins> | 13.11 | 8.84 |
| CLoSeR | 6.58 | 41.80 | 28.38 | 4.88 | 1.82 | 6.58 | 4.77 | 4.87 | 26.51 | <ins>5.64</ins> | 8.83 | <ins>12.79</ins> | 9.89 |
| VGGT&#8288;-&#8288;Long&#8288;+&#8288;+&nbsp;(π³) | 4.50 | <ins>34.14</ins> | <ins>20.04</ins> | **1.49** | **0.50** | 3.09 | 3.91 | 3.32 | 22.39 | 12.09 | 10.53 | **10.55** | <ins>8.19</ins> |
| π³&nbsp;(w&#8288;/&#8288;o&nbsp;Adapt.) | 4.05 | 67.80 | 35.33 | 2.16 | <ins>0.71</ins> | 3.35 | <ins>2.52</ins> | 3.25 | 22.74 | 14.74 | 12.75 | 15.40 | 10.16 |
| π⁴&nbsp;(w&#8288;/&#8288;o&nbsp;Adapt.) | <ins>2.97</ins> | 115.65 | **14.63** | 5.07 | 1.85 | **2.54** | **1.61** | <ins>1.69</ins> | **19.07** | 10.77 | **4.30** | 16.38 | **6.45** |

The last column reports the mean excluding sequence 01. The last three rows are VGGT-Long++ variants. Reference results are from Table 1 of [the paper](https://arxiv.org/abs/2611.41137).

Additional per-sequence ATE RMSE results for π³ and π⁴ on KITTI Odometry, KITTI-360, and nuPlan are available in [PR #1](https://github.com/ruixu15/vggt-long-plus-plus/pull/1#issuecomment-7543838849).

## Acknowledgements

We thank Zhijian Qiao for the initial π⁴ integration and metric-scale prior in [PR #1](https://github.com/ruixu15/vggt-long-plus-plus/pull/1).
