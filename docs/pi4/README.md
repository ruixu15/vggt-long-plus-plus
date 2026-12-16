# VGGT-Long++ (π⁴)

[π⁴](https://github.com/yyfz/Pi4) predicts geometry in metric units. VGGT-Long++ uses each chunk’s predicted scale as a soft prior in the scale graph. Online adaptation encourages overlapping chunks to agree on both the direction and magnitude of relative camera translations.

## Gallery

<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/ruixu15/vggt-long-plus-plus@main/media/pi4/Campus-by-Day.mp4"><img src="../../assets/pi4/campus-by-day-poster.webp" width="360" alt="Play Campus by Day, 3,716 frames"></a>
  <a href="https://cdn.jsdelivr.net/gh/ruixu15/vggt-long-plus-plus@main/media/pi4/San-Francisco.mp4"><img src="../../assets/pi4/san-francisco-poster.webp" width="360" alt="Play San Francisco, 3,996 frames"></a>
</p>

<p align="center"><em>4D reconstruction of Campus by Day (3,716 frames) and San Francisco (3,996 frames).</em></p>

## Setup

Install the π⁴ dependencies in a Python 3.12 environment and download the π⁴ and SALAD weights.

```bash
pip install -r requirements/pi4.txt
bash scripts/download_weights.sh pi4
```

## Usage

The [3D configuration](../../vggt_long_plus_plus/configs/models/pi4.yaml) enables online adaptation and gradient checkpointing by default.

```bash
vggt-long-plus-plus --images /path/to/images \
    --config configs/models/pi4.yaml --output outputs/my-sequence-pi4
```

For **4D reconstruction**, use [`--config configs/models/pi4_motion.yaml`](../../vggt_long_plus_plus/configs/models/pi4_motion.yaml) to track moving points across chunks.

## Evaluation

**Trajectory accuracy with uncalibrated monocular RGB.** Mean ATE RMSE (m, ↓) after one Sim(3) alignment per sequence. **Bold** and <ins>underline</ins> mark the best and second-best results per column. [Evaluation instructions](../../README.md#4-evaluation)

| Method | KITTI | Oxford Spires | VBR |
| :--- | ---: | ---: | ---: |
| VGGT-Long (π³) | 33.29 | 8.49 | 72.20 |
| VGGT-Long (DA3) | 16.83 | — | — |
| Glob3R | 13.21 | — | — |
| LingBot-Map | 29.13 | 7.32 | 29.45 |
| HorizonStream + LC | 17.98 | 7.93 | 17.64 |
| ABot-Recon + LC | 13.49 | 4.02 | 9.99 |
| SURE-Map + LC | 15.17 | 4.63 | 22.12 |
| AMB3R-SLAM | 13.11 | <ins>2.00</ins> | 7.42 |
| AMB3R-SLAM (Ω) | — | 2.30 | 7.15 |
| CLoSeR | 12.79 | 4.00 | 11.15 |
| **VGGT-Long++ (π³)** | <ins>10.55</ins> | **1.41** | **3.59** |
| **VGGT-Long++ (π⁴)** | **7.21** | 2.54 | <ins>6.64</ins> |

<details>
<summary><strong>KITTI Odometry</strong> · 11 sequences</summary>

| Method | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VGGT-Long&nbsp;(π³) | 12.95 | 111.96 | 82.96 | 10.12 | 1.36 | 9.16 | 5.75 | 3.44 | 68.65 | 26.33 | 33.45 | 33.29 |
| VGGT-Long&nbsp;(DA3) | 5.13 | 78.76 | 35.64 | 5.38 | 3.18 | 3.04 | 2.83 | 2.32 | 26.55 | 8.86 | 13.42 | 16.83 |
| Glob3R | **2.77** | 53.12 | 30.10 | <ins>1.53</ins> | 0.75 | 2.80 | <ins>2.67</ins> | 1.77 | 32.76 | **5.51** | 11.51 | 13.21 |
| LingBot-Map | 33.57 | 151.48 | 66.02 | 2.72 | 2.09 | 12.79 | 6.06 | 4.82 | **13.36** | 19.50 | 8.01 | 29.13 |
| HorizonStream&nbsp;+&nbsp;LC | 15.45 | 24.15 | 71.01 | 5.53 | <ins>0.72</ins> | 7.84 | 7.54 | 3.14 | 22.63 | 27.45 | 12.35 | 17.98 |
| ABot-Recon&nbsp;+&nbsp;LC | 11.70 | <ins>21.55</ins> | 39.00 | 4.38 | 2.93 | 6.00 | 8.70 | <ins>1.65</ins> | 22.30 | 13.99 | 16.17 | 13.49 |
| SURE-Map&nbsp;+&nbsp;LC | 20.59 | 39.54 | 35.85 | 2.28 | 1.33 | 17.48 | 3.36 | 3.99 | <ins>14.38</ins> | 17.87 | 10.20 | 15.17 |
| AMB3R-SLAM | 3.67 | 55.91 | 31.55 | 4.80 | 2.04 | <ins>2.68</ins> | 3.33 | 1.73 | 23.56 | 9.03 | <ins>5.96</ins> | 13.11 |
| CLoSeR | 6.58 | 41.80 | 28.38 | 4.88 | 1.82 | 6.58 | 4.77 | 4.87 | 26.51 | <ins>5.64</ins> | 8.83 | 12.79 |
| **VGGT-Long++&nbsp;(π³)** | 4.50 | 34.14 | <ins>20.04</ins> | **1.49** | **0.50** | 3.09 | 3.91 | 3.32 | 22.39 | 12.09 | 10.53 | <ins>10.55</ins> |
| **VGGT-Long++&nbsp;(π⁴)** | <ins>2.89</ins> | **17.86** | **14.99** | 4.77 | 2.08 | **2.41** | **1.59** | **1.41** | 18.04 | 9.19 | **4.04** | **7.21** |

</details>

<details>
<summary><strong>Oxford Spires</strong> · 10 sequences</summary>

KC = Keble College · OQ = Observatory Quarter · CC = Christ Church · BL = Bodleian Library

| Method | KC-02 | KC-03 | KC-04 | KC-05 | OQ-01 | OQ-02 | CC-02 | CC-03 | CC-05 | BL-02 | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VGGT-Long&nbsp;(π³) | <ins>1.49</ins> | 2.84 | 1.77 | 5.27 | 6.57 | 6.33 | 3.49 | 0.41 | 34.44 | 22.28 | 8.49 |
| LingBot-Map | 2.71 | 3.04 | 2.04 | 3.23 | 5.38 | 4.43 | 2.21 | 0.74 | 37.99 | 11.43 | 7.32 |
| HorizonStream&nbsp;+&nbsp;LC | 5.79 | 6.47 | 1.25 | 6.24 | 6.33 | 5.30 | 10.69 | 0.47 | 25.35 | 11.41 | 7.93 |
| ABot-Recon&nbsp;+&nbsp;LC | 4.24 | 1.70 | 2.04 | 4.44 | 4.60 | 4.40 | 3.07 | 0.85 | 9.03 | 5.76 | 4.02 |
| SURE-Map&nbsp;+&nbsp;LC | — | — | — | — | — | — | — | — | — | — | 4.63 |
| AMB3R-SLAM | 2.14 | <ins>0.69</ins> | 0.89 | 2.40 | <ins>2.62</ins> | <ins>3.11</ins> | <ins>1.37</ins> | **0.14** | 1.97 | 4.64 | <ins>2.00</ins> |
| AMB3R-SLAM&nbsp;(Ω) | 2.07 | **0.50** | **0.24** | **1.81** | 4.91 | 4.45 | **1.09** | <ins>0.19</ins> | **1.27** | 6.45 | 2.30 |
| CLoSeR | 3.12 | 2.92 | 1.40 | 3.89 | 5.45 | 5.79 | 2.30 | 1.12 | 8.02 | 5.95 | 4.00 |
| **VGGT-Long++&nbsp;(π³)** | **1.09** | 0.73 | 0.64 | <ins>1.88</ins> | **1.44** | **1.81** | 1.45 | 0.20 | 1.99 | **2.86** | **1.41** |
| **VGGT-Long++&nbsp;(π⁴)** | 2.94 | 0.82 | <ins>0.47</ins> | 2.84 | 4.02 | 4.40 | 3.66 | 0.31 | <ins>1.95</ins> | <ins>3.97</ins> | 2.54 |

</details>

<details>
<summary><strong>VBR</strong> · 7 sequences</summary>

| Method | Colosseo-0 | Campus-0 | Campus-1 | Pincio-0 | Spagna-0 | Diag-0 | Ciampino-1 | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VGGT-Long&nbsp;(π³) | 68.87 | 93.26 | 39.30 | 61.43 | 58.40 | **2.65** | 181.49 | 72.20 |
| LingBot-Map | 11.11 | 21.45 | 12.39 | 46.30 | 35.40 | 16.16 | 63.36 | 29.45 |
| HorizonStream&nbsp;+&nbsp;LC | 24.66 | 27.22 | 8.72 | 16.29 | 21.33 | 7.36 | 17.92 | 17.64 |
| ABot-Recon&nbsp;+&nbsp;LC | 16.70 | 8.10 | 4.30 | 5.16 | 17.96 | 9.71 | 8.01 | 9.99 |
| SURE-Map&nbsp;+&nbsp;LC | — | — | — | — | — | — | — | 22.12 |
| AMB3R-SLAM | 3.95 | 9.29 | 6.73 | 10.75 | 5.94 | 3.36 | 11.92 | 7.42 |
| AMB3R-SLAM&nbsp;(Ω) | <ins>2.52</ins> | 26.43 | 3.72 | <ins>3.95</ins> | <ins>5.10</ins> | <ins>2.66</ins> | **5.66** | 7.15 |
| CLoSeR | 14.23 | <ins>7.43</ins> | <ins>3.71</ins> | 9.78 | 13.04 | 12.92 | 16.93 | 11.15 |
| **VGGT-Long++&nbsp;(π³)** | **2.40** | **3.07** | **2.57** | **3.36** | **2.98** | 2.94 | <ins>7.84</ins> | **3.59** |
| **VGGT-Long++&nbsp;(π⁴)** | 3.39 | 8.69 | 4.62 | 5.11 | 5.27 | 4.17 | 15.24 | <ins>6.64</ins> |

</details>

The π⁴ results use the 3D configuration. All other results are from [our paper](https://arxiv.org/abs/2611.41137).

## Acknowledgements

We thank the authors of [π⁴](https://github.com/yyfz/Pi4) for sharing their code and pretrained weights. Early versions of the π⁴ inference adapter and metric-scale prior were contributed in [PR #1](https://github.com/ruixu15/vggt-long-plus-plus/pull/1).

## License

This project is licensed under the [VGGT License](../../LICENSE.txt). The [π⁴ code and weights](https://github.com/yyfz/Pi4#license) and other [third-party components](../../licenses/README.md) retain their respective licenses.
