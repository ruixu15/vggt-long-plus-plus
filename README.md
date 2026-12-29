<h1 align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="assets/title-mobile.svg">
    <img src="assets/title.svg" alt="VGGT-Long++: Optimize Scale, Align Geometry, and Adapt Online for Globally Consistent Long-Sequence 3D Reconstruction.">
  </picture>
</h1>

<p align="center">
  <strong>Related repositories</strong> · <a href="https://github.com/DengKaiCQ/VGGT-Long">VGGT-Long</a> · <a href="https://github.com/DengKaiCQ/Pi-Long">Pi-Long</a>
  &nbsp;|&nbsp; <a href="docs/pi4/README.md"><strong>VGGT-Long++ (π⁴)</strong></a> · <a href="docs/loopmap/README.md"><strong>VGGT-Long++ (LoopMap)</strong></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.41137">Paper</a> &nbsp;·&nbsp;
  <a href="https://ruixu15.github.io/vggt-long-plus-plus/">Project page</a> &nbsp;·&nbsp;
  <a href="#2-quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#4-evaluation">Evaluation</a> &nbsp;·&nbsp;
  <a href="#reconstruction-gallery">Gallery</a>
</p>

<p align="justify">
  <strong>Abstract.</strong> Extending feed-forward foundation models to long-sequence 3D reconstruction typically relies on registering adjacent overlapping chunks reconstructed independently. However, the same images may yield inconsistent geometric predictions across chunks, causing drift and degrading global reconstruction quality during sequential registration. VGGT-Long mitigates this issue through loop constraints and global Sim(3) optimization. Yet adjacent registration constraints still rely on local overlaps, while joint Sim(3) optimization may allow scale and pose errors to compensate for one another. A single similarity transformation also cannot fully resolve geometric discrepancies between chunks. Motivated by these observations, we propose <strong>VGGT-Long++</strong>, which extends this framework toward globally consistent long-sequence 3D reconstruction. Specifically, scale-wise graph optimization exploits long-range scale constraints from jointly reconstructed keyframe chunks to refine the registration chain of local chunks. Depth and affine alignment corrects residual geometric discrepancies across registered chunks through layer-wise depth adjustments and chunk-wise affine transformations. Camera-guided online adaptation further combines consistency and epipolar supervision to progressively improve the accuracy and cross-chunk consistency of subsequent predictions. Without additional offline training, VGGT-Long++ achieves state-of-the-art trajectory accuracy using uncalibrated monocular RGB, with average ATE RMSEs of 10.55, 1.41, and 3.59 m on KITTI, Oxford Spires, and VBR, respectively. Further evaluations demonstrate improved dense reconstruction quality and efficient streaming execution.
</p>

![VGGT-Long++ pipeline](assets/pipeline.png)

### 📰 News

- `[26 Dec 2026]` 🔥 **Long-sequence 3D reconstruction, nearly solved?**

  [VGGT-Long++ (LoopMap)](docs/loopmap/README.md) achieves **sub-meter ATE** on all 10 evaluated Oxford Spires sequences. It also enables streaming dense 3D reconstruction, averaging **18 FPS** on KITTI with a peak GPU memory allocation of just **6.09 GiB**.

  ***Or are our benchmarks simply not long enough?*** 👀

- `[30 Nov 2026]` The paper and code are now publicly available.
- `[24 Nov 2026]` Released the reconstruction and evaluation code.

### Updates

- `[26 Dec 2026]` Added support for [LoopMap](docs/loopmap/README.md), achieving mean ATE RMSEs of **4.00 m** on KITTI, **0.45 m** on Oxford Spires, and **3.11 m** on VBR. [Results and ablations](docs/loopmap/README.md#evaluation)
- `[18 Dec 2026]` Refactored the codebase around a unified backbone interface.
- `[18 Dec 2026]` Added support for [Depth Anything 3](docs/da3/README.md).
- `[16 Dec 2026]` Added [4D reconstruction and point tracking](docs/pi4/README.md#usage) for long monocular videos with π⁴. [Gallery](docs/pi4/README.md#gallery)
- `[15 Dec 2026]` Extended camera-guided online adaptation to π⁴, achieving a mean ATE RMSE of **7.21 m** across all 11 KITTI Odometry sequences. [Results](docs/pi4/README.md#evaluation)
- `[13 Dec 2026]` Optimized streaming reconstruction. VGGT-Long++ with online adaptation now reaches **31.12 FPS** on KITTI Odometry.
- `[08 Dec 2026]` Added support for π⁴. [Setup and usage](docs/pi4/README.md#setup)

## 1. Environment Setup

### Installation

We use Python 3.12 and PyTorch 2.12.1 with CUDA 12.6.

```bash
conda create -n vggt-long-plus-plus python=3.12 -y
conda activate vggt-long-plus-plus
pip install -r requirements.txt
```

### Download Pretrained Weights

Run the following script to download the pretrained π³ and SALAD weights to `weights/`.

```bash
bash scripts/download_weights.sh
```

## 2. Quick Start

Name your RGB frames in temporal order (e.g., `000001.jpg`, `000002.jpg`) and choose a new output directory.

```bash
vggt-long-plus-plus --images /path/to/images --output outputs/my-sequence
```

<details>
<summary>Evaluate your trajectory (optional)</summary>

Save the reference poses in input frame order, one camera-to-world matrix per line (row-major 3×4 or 4×4, OpenCV axes, translation in meters). [Evaluation setup](#4-evaluation)

```bash
vggt-long-plus-plus eval trajectory --prediction outputs/my-sequence \
    --reference /path/to/poses_c2w.txt
```

</details>

### Output Structure

```text
outputs/my-sequence/
├── final_map.ply       # Colored point cloud after confidence filtering and sampling
├── trajectory.txt      # One camera-to-world pose per frame
├── local/              # Depth, confidence, camera parameters, and depth adjustments per chunk
├── map_cameras.npz     # Aligned cameras, frame assignments, and chunk-to-world transforms
└── stream_map.sqlite3  # Streaming map database
```

### Configuration

Use `--config path/to/config.yaml` to override the [default settings](vggt_long_plus_plus/configs/base.yaml).

The default setting enables both `activation_checkpoint` and `head_checkpoint` (**5.08 GiB peak at 28.66 FPS** on KITTI Odometry). Set both to `false` for higher throughput.

<details>
<summary>Reconstruct a video with FFmpeg</summary>

```bash
mkdir -p dataset/my-video
ffmpeg -i video.mp4 -vf fps=10 dataset/my-video/%06d.png
vggt-long-plus-plus --images dataset/my-video --output outputs/my-video
```

</details>

## 3. Dataset Preparation (Optional)

Official downloads · [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) · [Oxford Spires](https://huggingface.co/datasets/ori-drs/oxford_spires_dataset) · [VBR](https://github.com/rvp-group/vbr-devkit#download-sequences) · [7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) · [NeuralRGBD](https://kaldir.vc.in.tum.de/neural_rgbd/neural_rgbd_data.zip)

`prepare` processes the full evaluation split by default. For KITTI (sequences 00–10), the example reads `data_odometry_color.zip` and `data_odometry_poses.zip` from `/data/raw/kitti`.

```bash
pip install -e '.[data]'
vggt-long-plus-plus prepare kitti --source /data/raw/kitti --output /data/kitti
```

<details>
<summary>Expected dataset layouts</summary>

| Dataset | Path from dataset root | Contents |
| --- | --- | --- |
| `kitti` | `.` | `sequences/<seq>/image_2/`, `poses/<seq>.txt` |
| `oxford_spires` | `<seq>/` | `images/`, `poses_c2w.txt`, `intrinsics.txt` |
| `vbr` | `<seq>/` | `camera_left/data/`, `frames.txt`, `ground_truth.txt` |
| `7scenes`, `nrgbd` | `<seq>/gt/` | `rgb/`, `depth/`, `traj.txt`, `intrinsics.txt` |

</details>

For raw VBR bags, install the decoder with `pipx install vbr-devkit==1.0.1`.

## 4. Evaluation

Evaluate a single sequence with `eval trajectory` or `eval dense`. Both read from the reconstruction output directory (`--prediction`) and print the results as JSON.

```bash
pip install -e '.[evaluation]'
```

### Camera Trajectory

Compare the estimated poses in `trajectory.txt` with ground truth on KITTI Odometry (`kitti`), Oxford Spires (`oxford_spires`), or VBR (`vbr`).

```bash
# Reconstruct KITTI sequence 04
vggt-long-plus-plus --benchmark kitti --sequence 04 \
    --data-root /data/kitti --output outputs/kitti/04

# Evaluate the trajectory
vggt-long-plus-plus eval trajectory kitti --sequence 04 \
    --data-root /data/kitti --prediction outputs/kitti/04
```

### Dense Reconstruction

On Oxford Spires, `eval dense` compares the reconstructed map with the laser scan. [Prepare the reference for your sequence](vggt_long_plus_plus/evaluation/oxford_map/README.md).

```bash
vggt-long-plus-plus eval dense oxford_spires \
    --reference references/christ-church-02 \
    --prediction outputs/oxford_spires/christ-church-02
```

<details>
<summary>Indoor benchmarks · 7-Scenes (<code>7scenes</code>) and NeuralRGBD (<code>nrgbd</code>)</summary>

The evaluator reads the RGB-D reference from `<seq>/gt/`.

```bash
vggt-long-plus-plus eval dense 7scenes --sequence heads_seq-01 \
    --data-root /data/seven_scenes --prediction outputs/7scenes/heads_seq-01
```

</details>

## Reconstruction Gallery

<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/ruixu15/vggt-long-plus-plus@main/media/Campus-Outdoors.mp4"><img src="assets/campus/outdoors-poster.webp" width="240" alt="Play Campus Outdoors"></a>
  <a href="https://cdn.jsdelivr.net/gh/ruixu15/vggt-long-plus-plus@main/media/Campus-Atrium.mp4"><img src="assets/campus/atrium-poster.webp" width="240" alt="Play Campus Atrium"></a>
  <a href="https://cdn.jsdelivr.net/gh/ruixu15/vggt-long-plus-plus@main/media/Campus-at-Night.mp4"><img src="assets/campus/night-poster.webp" width="240" alt="Play Campus at Night"></a>
</p>

<p align="center"><em>Reconstruction excerpts from our recordings at Nanjing University.</em></p>

<p align="center"><a href="assets/reconstructions.jpg"><img src="assets/reconstructions.jpg" width="720" alt="Colosseo-0 at the top, Bodleian-02 and a street-corner detail at lower left, and KITTI 02 at lower right"></a></p>

<p align="center"><em>Full reconstructions of Colosseo-0 (VBR, top), Bodleian-02 (Oxford Spires, lower left), and KITTI 02 (lower right).</em></p>

## Acknowledgements

We thank the authors of [VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long), [π³](https://github.com/yyfz/Pi3), [π⁴](https://github.com/yyfz/Pi4), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), and [LoopMap](https://github.com/facebookresearch/loopmap) for sharing their work.

## Citation

```bibtex
@misc{xu2026vggtlongoptimizescalealign,
  title = {{VGGT-Long++}: Optimize Scale, Align Geometry, and Adapt Online
           for Globally Consistent Long-Sequence {3D} Reconstruction},
  author = {Rui Xu and Kai Deng and Siyuan Gao and Yigong Zhang and Jin Xie},
  year = {2026},
  eprint = {2611.41137},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2611.41137}
}
```

## License

This project is licensed under the [VGGT License](LICENSE.txt). Third-party components and pretrained weights retain their respective licenses. See the [third-party notices](licenses/README.md) for details.
