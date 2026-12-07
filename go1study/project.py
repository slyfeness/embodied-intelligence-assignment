"""Project paths, hash recording, and local-only results."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("GO1_PROJECT", "/file_storage01/home/weiyu/lanyi/projects/go1_push_curriculum"))


def load_json(path):
    return json.loads(Path(path).read_text())


def config():
    return load_json(ROOT / "configs/study.json")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

