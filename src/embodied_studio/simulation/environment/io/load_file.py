import json
import os
from pathlib import Path

import yaml


def load_yaml(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} does not exist.")
    with open(file_path, encoding="utf-8") as f:
        value = yaml.safe_load(f)
    if value is None:
        raise ValueError(f"File {file_path} is empty.")
    return value


def load_json(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} does not exist.")
    return json.loads(Path(file_path).read_text(encoding="utf-8"))
