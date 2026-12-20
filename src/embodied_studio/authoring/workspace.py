"""Retain authoring work separately from explicit runtime task payloads.

Internal project layout; this is not a public scene schema or an OS sandbox.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

FORMAT = "embodied-studio.scene-workspace"
AREAS = ("inputs", "authoring", "scratch", "runtime", "evidence")


@dataclass(frozen=True)
class SceneWorkspace:
    root: Path

    @classmethod
    def create(cls, root: Path) -> SceneWorkspace:
        root = Path(root).absolute()
        root = root.parent.resolve(strict=True) / root.name
        root.mkdir(mode=0o700)
        for name in AREAS:
            (root / name).mkdir()
        (root / "workspace.json").write_text(json.dumps({"format": FORMAT}) + "\n")
        return cls.open(root)

    @classmethod
    def open(cls, root: Path) -> SceneWorkspace:
        given = Path(root).absolute()
        marker = given / "workspace.json"
        if not (marker.is_file() or marker.is_symlink()):
            from embodied_studio.task_api import DRAFT_FILE

            if any((folder / DRAFT_FILE).is_file() for folder in (given, *given.parents)):
                raise ValueError(
                    f"Not a scene workspace: {given} is in a draft from `task import`. To edit a Full ZIP, import "
                    "it into a Studio project with "
                    "`embodied-studio studio project <title> --import <full.zip> --profiles <profiles.json>`"
                )
            raise ValueError(
                f"Not a scene workspace: {given}; create one with `embodied-studio task tools --project <dir> init`"
            )
        root = given.resolve(strict=True)
        marker = root / "workspace.json"
        if marker.is_symlink() or marker.stat().st_size > 4096:
            raise ValueError("Invalid workspace marker")
        if json.loads(marker.read_text()) != {"format": FORMAT}:
            raise ValueError("Unsupported scene workspace")
        for name in AREAS:
            path = root / name
            if path.is_symlink() or not path.is_dir():
                raise ValueError(f"Workspace area must be a real directory: {name}")
        return cls(root)

    def instructions(self) -> str:
        return """Use Blender for scene geometry, materials and layout.
Keep inputs/ for the user's selected reference media and requirements;
authoring/ only for what a rebuild reads: Blender scripts, editable .blend sources,
their data files and the criteria files the check tools read;
scratch/ for candidate builds, attempts, notes and the plan, structure and delivery
files the checkpoint tools read; evidence/ for checks and previews;
runtime/ for explicitly prepared, portable Python/YAML task code and assets.
Do not sweep the whole project into a task.
Selected reference images are not automatically policy observations.
Use the shared construction library as guidance, not an object-name dispatch table.
Unsupported requirements may be implemented locally without promoting them to
the shared library or weakening the requested behavior. Retain effective settings,
source provenance and actual validation evidence in scratch/ or evidence/. Studio keeps
saved versions and their change records: never copy a saved version or write hash lists
of project files. Blender export is geometry
construction only; it does not validate IsaacLab physics, robot reach or scoring.
Evaluation loads finalized resources and never calls Scene Agent to rebuild them.
"""
