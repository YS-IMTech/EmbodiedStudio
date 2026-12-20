"""Simulation paths, read from the environment on import, and the results folder name.

Every simulator process sets EMBODIED_STUDIO_ASSETS_ROOT to the shared robot and scene assets and
EMBODIED_STUDIO_TASK_PACKAGE to the selected task package; in a process without them these paths are None.
"""

import os

BENCHMARK = "robocha-40"
ASSETS_PATH = os.environ.get("EMBODIED_STUDIO_ASSETS_ROOT") or None
ROBOTS_PATH = os.path.join(ASSETS_PATH, "Robots") if ASSETS_PATH else None
ENV_CONFIG_PATH = (
    os.path.join(os.environ["EMBODIED_STUDIO_TASK_PACKAGE"], "env_cfg")
    if os.environ.get("EMBODIED_STUDIO_TASK_PACKAGE")
    else None
)
