"""Benchmark profiles inherit the common reconstruction configuration."""

from pathlib import Path

BENCHMARK_NAMES = {
    "kitti": "KITTI Odometry",
    "oxford_spires": "Oxford Spires",
    "vbr": "VBR",
    "7scenes": "7-Scenes",
    "nrgbd": "NeuralRGBD",
}
PROFILES = tuple(BENCHMARK_NAMES)
CONFIG_DIR = Path(__file__).with_name("configs")


def merge(base, overrides):
    result = dict(base)
    for key, value in overrides.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and key in result
            else value
        )
    return result


def load_config(profile="base", overrides=None):
    path = (
        CONFIG_DIR / "base.yaml"
        if profile == "base"
        else CONFIG_DIR / "benchmarks" / f"{profile}.yaml"
    )
    config = read_yaml(path)
    return merge(config, read_yaml(Path(overrides))) if overrides else config


def read_yaml(path):
    import yaml

    values = yaml.safe_load(path.read_text()) or {}
    parent = values.pop("extends", None)
    return merge(read_yaml(path.parent / parent), values) if parent else values
