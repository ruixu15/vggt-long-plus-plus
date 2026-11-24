"""Selective extraction from benchmark ZIP archives."""

import shutil
from pathlib import Path
from zipfile import ZipFile


def unpack(archive, destination, keep, strip_prefix=""):
    """Extract only the selected members, under the destination directory."""
    destination = Path(destination).resolve()
    with ZipFile(archive) as packed:
        for item in packed.infolist():
            if item.is_dir() or not keep(item.filename):
                continue
            target = (destination / item.filename.removeprefix(strip_prefix)).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Invalid archive path: {item.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with packed.open(item) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
