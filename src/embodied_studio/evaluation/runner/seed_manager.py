"""The layouts of a saved task, handed out in numeric file order, one batch of environments at a time."""

from collections.abc import Mapping
import os
from pathlib import Path
import re
from typing import Any

from embodied_studio.simulation.environment.io.load_file import load_json


class SeedManager:
    def __init__(self, config: Mapping[str, Any]):
        self.num_envs = int(config["num_envs"])
        self.task_name = str(config["task_name"])

    def init_eval(self):
        package = os.environ.get("EMBODIED_STUDIO_TASK_PACKAGE")
        if not package:
            raise RuntimeError("Evaluation reads layouts from a saved task package")
        pattern = re.compile(rf"{re.escape(self.task_name)}_\d+\.json")
        files = sorted(
            (path for path in (Path(package) / "layouts").iterdir() if pattern.fullmatch(path.name)),
            key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
        )
        # A layout id is the file's position in numeric order.
        self.seed_info = {layout_id: str(path) for layout_id, path in enumerate(files)}
        self.seed_list = list(self.seed_info)
        self.ed_idx = len(self.seed_list)
        self.idx = 0

    def get_seeds(self, max_count: int) -> list[int] | None:
        if self.idx >= self.ed_idx:
            return None
        batch_size = min(self.num_envs, max(0, int(max_count)))
        if batch_size == 0:
            return None
        batch = self.seed_list[self.idx : min(self.idx + batch_size, self.ed_idx)]
        self.idx += len(batch)
        return batch

    def check_layout(self, seed: int) -> None:
        path = self.seed_info.get(seed)
        if path is None:
            raise ValueError(f"Seed {seed} not found in seed list.")
        if not os.path.exists(path):
            raise ValueError(f"Scene layout file not found for seed {seed} at expected path {path}.")
        load_json(path)  # a corrupt layout fails the reset
