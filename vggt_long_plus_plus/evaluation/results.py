"""Write and display evaluation results for one sequence."""

import json
import os
from pathlib import Path
from uuid import uuid4


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as f:
            if path.is_file():
                os.fchmod(f.fileno(), path.stat().st_mode & 0o777)
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def report(result, output=None):
    if output is not None:
        atomic_json(output, result)
    print(json.dumps(result, indent=2, allow_nan=False))
