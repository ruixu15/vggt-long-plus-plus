from functools import lru_cache

import numpy as np

# Kinect depth-to-RGB calibration. Source and terms in licenses/README.md.
DEPTH_TO_RGB = np.array(
    [
        [
            0.99996518012567637,
            0.0026765126468950343,
            -0.0079041012313000904,
            -0.025558943178152542,
        ],
        [
            -0.0027409311281316700,
            0.99996302803027592,
            -0.0081504520778013286,
            0.00010109636268061706,
        ],
        [
            0.0078819942130445332,
            0.0081718328771890631,
            0.99993554558014031,
            0.0020318321729487039,
        ],
        [0, 0, 0, 1],
    ],
    dtype=np.float64,
)


@lru_cache(maxsize=1)
def _depth_pixels() -> np.ndarray:
    y, x = np.mgrid[:480, :640]
    return np.stack([x.ravel() + 0.5, y.ravel() + 0.5])


def project_seven_scenes_depth(raw_mm: np.ndarray) -> np.ndarray:
    """Project Kinect depths to RGB with half-pixel centres and a z-buffer."""
    depth = raw_mm.astype(np.float32).ravel() / 1000
    valid = (depth > 0) & (depth < 100)
    depth = depth[valid]
    eye = np.ones((4, len(depth)), dtype=np.float64)
    eye[:2] = (_depth_pixels()[:, valid] - np.array([[320], [240]])) / 585
    eye[:2] *= depth
    eye[2] = depth
    eye = DEPTH_TO_RGB @ eye
    px = np.rint(eye[0] / eye[2] * 525 + 320).astype(np.int64)
    py = np.rint(eye[1] / eye[2] * 525 + 240).astype(np.int64)
    inside = (px >= 0) & (px < 640) & (py >= 0) & (py < 480)
    registered = np.full(640 * 480, 2000, dtype=np.float32)
    np.minimum.at(registered, py[inside] * 640 + px[inside], eye[2, inside])
    registered[registered > 1000] = 0
    return (1000 * registered.reshape(480, 640)).astype(np.uint16)
