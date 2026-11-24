# Oxford Spires Dense Reconstruction Evaluation

Evaluate a reconstruction against the laser-scanned surfaces visible from the cameras in a single sequence. The example below uses `christ-church-02`.

From the repository root, install the evaluation dependencies.

```bash
pip install -e '.[evaluation]'
```

## 1. Prepare the laser reference

Build the reference once per sequence and reuse it across methods. For `christ-church-02`, use the rectified sequence, the front-camera calibration (`cam0.yaml`), and the merged Christ Church laser scan. [Oxford Spires downloads](https://huggingface.co/datasets/ori-drs/oxford_spires_dataset)

<details>
<summary>Prepare the rectified sequence from raw data</summary>

Keep these files in their original layout under `/data/raw/oxford_spires`. [Dataset preparation](../../../README.md#3-dataset-preparation-optional)

```text
calibration/
├── cam0.yaml
└── cam-lidar-imu.yaml
sequences/2024-03-18-christ-church-02/
├── raw/images.zip
└── processed/trajectory/gt-tum.txt
```

```bash
vggt-long-plus-plus prepare oxford_spires --sequence christ-church-02 \
    --source /data/raw/oxford_spires --output /data/oxford_spires
```

</details>

```bash
vggt-long-plus-plus prepare oxford-reference \
    --sequence-dir /data/oxford_spires/christ-church-02 \
    --calibration /data/raw/oxford_spires/calibration/cam0.yaml \
    --scan /data/raw/oxford_spires/ground_truth_map/christ-church/merged-cloud-1cm.pcd \
    --output references/christ-church-02
```

For scans in E57 format, run `pip install -e '.[e57]'`.

## 2. Evaluate the reconstruction

Set `--prediction` to the VGGT-Long++ output directory. The evaluator recovers an aligned pointmap for each reference frame from `local/` and `map_cameras.npz` using all valid depth pixels.

```bash
vggt-long-plus-plus eval dense oxford_spires \
    --reference references/christ-church-02 \
    --prediction outputs/oxford_spires/christ-church-02
```

The primary metrics are Chamfer distance in meters (`chamfer_m`) and F1 at 4 m, reported as a percentage (`f1_400cm_pct`). The evaluator aligns the reconstruction to the reference with a global Sim(3) fit to corresponding 3D points followed by rigid ICP refinement.

<details>
<summary>Evaluate external pointmaps</summary>

Set `--prediction` to a directory with the following files. Provide a camera pose and a pointmap for each reference frame, using the frame IDs of the rectified images.

| File | Contents |
| --- | --- |
| `trajectory.npz` | Scalar strings `sequence`, `method`, and `track`, integer `frame_ids`, and `poses` of shape N × 4 × 4 in the OpenCV camera-to-world convention. |
| `points/<frame_id>.npy` | An H × W × 3 pointmap in the same world frame as the camera poses. Use `NaN` for missing pixels. |

</details>
