# VGGT-Long++ (LoopMap)

VGGT-Long++ extends [LoopMap](https://github.com/facebookresearch/loopmap) to streaming dense 3D reconstruction from long monocular videos, estimating camera poses and dense depth for every frame.

## Setup

Accept the [LoopMap license](https://huggingface.co/facebook/loopmap) on Hugging Face, then run the following commands in a Python 3.12 environment.

```bash
pip install -r requirements/loopmap.txt
hf auth login
bash scripts/download_weights.sh loopmap
```

## Usage

The [default configuration](../../vggt_long_plus_plus/configs/models/loopmap.yaml) enables online adaptation and gradient checkpointing. LoopMap runs 2 refinement steps for local chunks and 4 for keyframe and loop-closure chunks.

```bash
vggt-long-plus-plus --images /path/to/images \
    --config configs/models/loopmap.yaml --output outputs/my-sequence-loopmap
```

For adaptive stopping, set `local`, `keyframe`, or `loop` under `model.iterations` to `adaptive`.

## Evaluation

**Trajectory accuracy with uncalibrated monocular RGB.** We report ATE RMSE (m, ↓) after one Sim(3) alignment per sequence. Benchmark scores are means over sequences. **Bold** and <ins>underline</ins> mark the best and second-best results in each column. [Evaluation instructions](../../README.md#4-evaluation)

| Method | KITTI | Oxford Spires | VBR |
| :--- | ---: | ---: | ---: |
| VGGT-Long (π³) | 33.29 | 8.49 | 72.20 |
| VGGT-Long (DA3) | 16.83 | — | — |
| Glob3R | 13.21 | — | — |
| LingBot-Map | 29.13 | 7.32 | 29.45 |
| HorizonStream + LC | 17.98 | 7.93 | 17.64 |
| ABot-Recon + LC | 13.49 | 4.02 | 9.99 |
| SURE-Map + LC | 15.17 | 4.63 | 22.12 |
| AMB3R-SLAM | 13.11 | 2.00 | 7.42 |
| AMB3R-SLAM (Ω) | — | 2.30 | 7.15 |
| CLoSeR | 12.79 | 4.00 | 11.15 |
| VGGT-Long++ (π³) | 10.55 | <ins>1.41</ins> | <ins>3.59</ins> |
| [VGGT-Long++ (DA3)](../da3/README.md#evaluation) | 10.02 | — | — |
| [VGGT-Long++ (π⁴)](../pi4/README.md#evaluation) | <ins>7.21</ins> | 2.54 | 6.64 |
| **VGGT-Long++ (LoopMap)** | **4.04** | **0.45** | **3.13** |

<details>
<summary><strong>KITTI Odometry</strong> · 11 sequences</summary>

| Method | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VGGT-Long&nbsp;(π³) | 12.95 | 111.96 | 82.96 | 10.12 | 1.36 | 9.16 | 5.75 | 3.44 | 68.65 | 26.33 | 33.45 | 33.29 |
| VGGT-Long&nbsp;(DA3) | 5.13 | 78.76 | 35.64 | 5.38 | 3.18 | 3.04 | 2.83 | 2.32 | 26.55 | 8.86 | 13.42 | 16.83 |
| Glob3R | **2.77** | 53.12 | 30.10 | 1.53 | 0.75 | 2.80 | 2.67 | 1.77 | 32.76 | <ins>5.51</ins> | 11.51 | 13.21 |
| LingBot-Map | 33.57 | 151.48 | 66.02 | 2.72 | 2.09 | 12.79 | 6.06 | 4.82 | <ins>13.36</ins> | 19.50 | 8.01 | 29.13 |
| HorizonStream&nbsp;+&nbsp;LC | 15.45 | 24.15 | 71.01 | 5.53 | <ins>0.72</ins> | 7.84 | 7.54 | 3.14 | 22.63 | 27.45 | 12.35 | 17.98 |
| ABot-Recon&nbsp;+&nbsp;LC | 11.70 | 21.55 | 39.00 | 4.38 | 2.93 | 6.00 | 8.70 | 1.65 | 22.30 | 13.99 | 16.17 | 13.49 |
| SURE-Map&nbsp;+&nbsp;LC | 20.59 | 39.54 | 35.85 | 2.28 | 1.33 | 17.48 | 3.36 | 3.99 | 14.38 | 17.87 | 10.20 | 15.17 |
| AMB3R-SLAM | 3.67 | 55.91 | 31.55 | 4.80 | 2.04 | 2.68 | 3.33 | 1.73 | 23.56 | 9.03 | 5.96 | 13.11 |
| CLoSeR | 6.58 | 41.80 | 28.38 | 4.88 | 1.82 | 6.58 | 4.77 | 4.87 | 26.51 | 5.64 | 8.83 | 12.79 |
| VGGT-Long++&nbsp;(π³) | 4.50 | 34.14 | 20.04 | <ins>1.49</ins> | **0.50** | 3.09 | 3.91 | 3.32 | 22.39 | 12.09 | 10.53 | 10.55 |
| VGGT-Long++&nbsp;(DA3) | 4.81 | 26.84 | 28.29 | 4.13 | 1.60 | 2.87 | 2.66 | 2.47 | 20.85 | 8.17 | 7.57 | 10.02 |
| VGGT-Long++&nbsp;(π⁴) | <ins>2.89</ins> | <ins>17.86</ins> | <ins>14.99</ins> | 4.77 | 2.08 | <ins>2.41</ins> | **1.59** | <ins>1.41</ins> | 18.04 | 9.19 | **4.04** | <ins>7.21</ins> |
| **VGGT-Long++&nbsp;(LoopMap)** | 2.99 | **5.92** | **10.37** | **0.87** | 0.81 | **1.64** | <ins>1.88</ins> | **0.86** | **9.40** | **5.05** | <ins>4.62</ins> | **4.04** |

</details>

<details>
<summary><strong>Oxford Spires</strong> · 10 sequences</summary>

KC = Keble College · OQ = Observatory Quarter · CC = Christ Church · BL = Bodleian Library

| Method | KC-02 | KC-03 | KC-04 | KC-05 | OQ-01 | OQ-02 | CC-02 | CC-03 | CC-05 | BL-02 | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VGGT-Long&nbsp;(π³) | 1.49 | 2.84 | 1.77 | 5.27 | 6.57 | 6.33 | 3.49 | 0.41 | 34.44 | 22.28 | 8.49 |
| LingBot-Map | 2.71 | 3.04 | 2.04 | 3.23 | 5.38 | 4.43 | 2.21 | 0.74 | 37.99 | 11.43 | 7.32 |
| HorizonStream&nbsp;+&nbsp;LC | 5.79 | 6.47 | 1.25 | 6.24 | 6.33 | 5.30 | 10.69 | 0.47 | 25.35 | 11.41 | 7.93 |
| ABot-Recon&nbsp;+&nbsp;LC | 4.24 | 1.70 | 2.04 | 4.44 | 4.60 | 4.40 | 3.07 | 0.85 | 9.03 | 5.76 | 4.02 |
| SURE-Map&nbsp;+&nbsp;LC | — | — | — | — | — | — | — | — | — | — | 4.63 |
| AMB3R-SLAM | 2.14 | 0.69 | 0.89 | 2.40 | 2.62 | 3.11 | 1.37 | <ins>0.14</ins> | 1.97 | 4.64 | 2.00 |
| AMB3R-SLAM&nbsp;(Ω) | 2.07 | <ins>0.50</ins> | <ins>0.24</ins> | <ins>1.81</ins> | 4.91 | 4.45 | <ins>1.09</ins> | 0.19 | <ins>1.27</ins> | 6.45 | 2.30 |
| CLoSeR | 3.12 | 2.92 | 1.40 | 3.89 | 5.45 | 5.79 | 2.30 | 1.12 | 8.02 | 5.95 | 4.00 |
| VGGT-Long++&nbsp;(π³) | <ins>1.09</ins> | 0.73 | 0.64 | 1.88 | <ins>1.44</ins> | <ins>1.81</ins> | 1.45 | 0.20 | 1.99 | <ins>2.86</ins> | <ins>1.41</ins> |
| VGGT-Long++&nbsp;(π⁴) | 2.94 | 0.82 | 0.47 | 2.84 | 4.02 | 4.40 | 3.66 | 0.31 | 1.95 | 3.97 | 2.54 |
| **VGGT-Long++&nbsp;(LoopMap)** | **0.29** | **0.18** | **0.13** | **0.20** | **0.45** | **0.81** | **0.85** | **0.05** | **0.97** | **0.60** | **0.45** |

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
| AMB3R-SLAM&nbsp;(Ω) | 2.52 | 26.43 | 3.72 | 3.95 | 5.10 | <ins>2.66</ins> | **5.66** | 7.15 |
| CLoSeR | 14.23 | 7.43 | 3.71 | 9.78 | 13.04 | 12.92 | 16.93 | 11.15 |
| VGGT-Long++&nbsp;(π³) | <ins>2.40</ins> | <ins>3.07</ins> | **2.57** | <ins>3.36</ins> | <ins>2.98</ins> | 2.94 | <ins>7.84</ins> | <ins>3.59</ins> |
| VGGT-Long++&nbsp;(π⁴) | 3.39 | 8.69 | 4.62 | 5.11 | 5.27 | 4.17 | 15.24 | 6.64 |
| **VGGT-Long++&nbsp;(LoopMap)** | **1.96** | **2.66** | <ins>2.58</ins> | **2.22** | **1.31** | 3.03 | 8.17 | **3.13** |

</details>

Results for the baselines and VGGT-Long++ (π³) are from [our paper](https://arxiv.org/abs/2611.41137).

**Streaming performance.** With online adaptation and gradient checkpointing enabled, VGGT-Long++ (LoopMap) averages **18.00 FPS** across all 11 KITTI Odometry sequences on an NVIDIA RTX 4090, with a peak GPU memory allocation of **6.08 GiB** in PyTorch.

### Ablation Study

Mean ATE RMSE (m, ↓) for VGGT-Long++ (LoopMap).

| Scale graph | Loop closure | Consistency loss | Epipolar loss | KITTI | Oxford Spires | VBR |
| :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| ✗ | ✗ | ✓ | ✓ | 21.18 | 1.11 | 56.45 |
| ✓ | ✗ | ✓ | ✓ | 7.74 | 0.51 | 29.22 |
| ✗ | ✓ | ✓ | ✓ | 9.37 | 0.90 | 6.75 |
| ✓ | ✓ | ✗ | ✗ | <ins>4.13</ins> | <ins>0.46</ins> | **2.56** |
| ✓ | ✓ | ✓ | ✗ | **4.04** | 0.50 | 3.15 |
| ✓ | ✓ | ✓ | ✓ | **4.04** | **0.45** | <ins>3.13</ins> |
