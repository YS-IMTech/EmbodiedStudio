"""Blender capability exposed to the authoring session as host tools."""

import base64
from pathlib import Path

from embodied_studio.authoring.construction.blender.blender import BlenderBuilder, inspect_build
from embodied_studio.authoring.workspace import SceneWorkspace
from embodied_studio.models.agents.tools import Tool, ToolResult


class BlenderTools:
    def __init__(self, workspace: SceneWorkspace, executable: Path, *, timeout: float, inherited_fds=()):
        self.workspace = workspace
        self.builder = BlenderBuilder(executable, inherited_fds=inherited_fds, on_record=self._record)
        self.timeout = timeout
        self.builds = []
        self.before_build = None
        self.tools = [
            Tool(
                "studio_build_blender",
                "Run a saved Python script relative to authoring/ in Blender. The script creates "
                "the scene and a preview camera. The host retains .blend, geometry-only USD, object "
                "metadata and a rendered PNG, returning the image for visual inspection. Use for "
                "construction and local repair. No native physics or task acceptance is implied.",
                {
                    "type": "object",
                    "properties": {"script": {"type": "string", "minLength": 1}},
                    "required": ["script"],
                    "additionalProperties": False,
                },
                self.build,
            )
        ]

    def _record(self, report):
        self.builds[:] = [build for build in self.builds if build["build_id"] != report["build_id"]]
        self.builds.append(report)

    async def build(self, arguments):
        if not isinstance(arguments, dict) or set(arguments) != {"script"} or not isinstance(arguments["script"], str):
            return ToolResult.text({"error": "Select one authoring-relative script"}, success=False)
        try:
            if self.before_build is not None:
                self.before_build()
            options = {"structure_review": True} if self.before_build is not None else {}
            report = await self.builder.build(self.workspace, arguments["script"], timeout=self.timeout, **options)
            result = ToolResult.text(report, success=report["status"] == "built")
            if report["status"] == "built":
                inspect_build(self.workspace, report["build_id"])
                path = self.workspace.root / report["directory"] / "output/preview.png"
                result.content.append(
                    {
                        "type": "image",
                        "url": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode(),
                    }
                )
                if report["structure_review_requested"]:
                    structure = self.workspace.root / report["directory"] / "output/structure.png"
                    result.content.append(
                        {
                            "type": "text",
                            "text": "Same camera and geometry, neutral material override. "
                            "Inspect silhouette, parts and openings.",
                        }
                    )
                    result.content.append(
                        {
                            "type": "image",
                            "url": "data:image/png;base64," + base64.b64encode(structure.read_bytes()).decode(),
                        }
                    )
            else:
                log = self.workspace.root / report["directory"] / "blender.log"
                if log.is_file():
                    result.content.append({"type": "text", "text": log.read_text(errors="replace")[-12000:]})
            return result
        except (OSError, ValueError, RuntimeError) as exc:
            return ToolResult.text({"error": str(exc)}, success=False)
