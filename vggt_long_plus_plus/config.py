"""Compose reconstruction, benchmark and backbone settings."""

from pathlib import Path

BENCHMARK_NAMES = {
    "kitti": "KITTI Odometry",
    "oxford_spires": "Oxford Spires",
    "vbr": "VBR",
    "7scenes": "7-Scenes",
    "nrgbd": "NeuralRGBD",
}
PROFILES = tuple(BENCHMARK_NAMES)
CONFIG_DIR = Path(__file__).resolve().with_name("configs")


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
    import yaml

    sources = set()

    def read_yaml(path):
        sources.add(path.resolve())
        values = yaml.safe_load(path.read_text()) or {}
        parent = values.pop("extends", None)
        return merge(read_yaml(path.parent / parent), values) if parent else values

    path = (
        CONFIG_DIR / "base.yaml"
        if profile == "base"
        else CONFIG_DIR / "benchmarks" / f"{profile}.yaml"
    )
    config = read_yaml(path)
    custom = read_yaml(Path(overrides)) if overrides else {}
    backbone = custom.get("model", {}).get("backbone", config["model"]["backbone"])
    preset = CONFIG_DIR / "models" / f"{backbone}.yaml"
    if preset not in sources:
        config = merge(config, read_yaml(preset))
    return merge(config, custom)


def confidence_ratio(config, stage) -> float | None:
    if config["confidence"]["enabled"]:
        return config[stage]["confidence_threshold_ratio"]
    return None


def alignment_confidence(config) -> tuple[float | None, bool]:
    ratio = confidence_ratio(config, "alignment")
    use_scale = config["alignment"]["scale"]["use_depth_confidence_intersection"]
    return ratio, ratio is not None and use_scale
