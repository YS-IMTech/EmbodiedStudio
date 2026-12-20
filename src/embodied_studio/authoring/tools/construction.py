"""Read-only shared-reference tools for an explicitly pinned authoring session.

The model interprets user inputs and selects candidates. These tools never
construct objects, import referenced Python modules, change profiles or promote
task-local code. Native execution remains a separate Studio capability.
"""

from __future__ import annotations

from pathlib import Path

from embodied_studio.authoring.construction.references import CatalogError, ReferenceCatalog
from embodied_studio.models.agents.tools import Tool, ToolResult


class ConstructionReferenceTools:
    """Expose the catalog reader as authoring session tools.

    Create one instance for a job's selected library revision. The caller adds
    ``tools`` and ``instructions()`` to its session; no global latest version is
    selected and no existing runtime or model configuration is changed.
    """

    def __init__(self, directory: Path):
        self._catalog = ReferenceCatalog(directory)
        self.version = self._catalog.find()["catalog_version"]
        self.tools = [
            Tool(
                "studio_find_construction_references",
                "Find reference metadata in the job's pinned shared library. "
                "Use an empty query to discover kinds and match fields. "
                "Results are candidates, not automatically chosen methods or "
                "verified physical capabilities. Read selected IDs next.",
                {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "minLength": 1},
                        "matches": {
                            "type": "object",
                            "additionalProperties": {"type": "string", "minLength": 1},
                        },
                    },
                    "additionalProperties": False,
                },
                self._find,
            ),
            Tool(
                "studio_read_construction_references",
                "Read selected reference IDs and their verified file dependencies. "
                "Returns source, applicability, actual validation scope and "
                "limitations where recorded. Reading does not execute builders "
                "or prove that a combination works.",
                {
                    "type": "object",
                    "properties": {
                        "entry_ids": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 64,
                            "items": {"type": "string", "minLength": 1},
                        },
                    },
                    "required": ["entry_ids"],
                    "additionalProperties": False,
                },
                self._read,
            ),
        ]

    @staticmethod
    def _error(code: str, message: str) -> ToolResult:
        return ToolResult.text(
            {"error": {"code": code, "message": message}, "native_construction_performed": False},
            success=False,
        )

    async def _find(self, arguments: dict) -> ToolResult:
        if not isinstance(arguments, dict) or set(arguments) - {"kind", "matches"}:
            return self._error("invalid_arguments", "Use only kind and matches.")
        if "kind" in arguments and (not isinstance(arguments["kind"], str) or not arguments["kind"].strip()):
            return self._error("invalid_arguments", "Kind must be nonempty text.")
        if "matches" in arguments and not isinstance(arguments["matches"], dict):
            return self._error("invalid_arguments", "Matches must be a text-field object.")
        try:
            return ToolResult.text(self._catalog.find(**arguments))
        except CatalogError:
            return self._error("invalid_arguments", "Match fields and values must be nonempty text.")

    async def _read(self, arguments: dict) -> ToolResult:
        if not isinstance(arguments, dict) or set(arguments) != {"entry_ids"}:
            return self._error("invalid_arguments", "Provide only entry_ids.")
        identities = arguments["entry_ids"]
        if (
            not isinstance(identities, list)
            or not 1 <= len(identities) <= 64
            or any(not isinstance(item, str) or not item.strip() for item in identities)
        ):
            return self._error("invalid_arguments", "Select between 1 and 64 nonempty reference IDs.")
        try:
            return ToolResult.text(self._catalog.read(identities))
        except CatalogError:
            return self._error(
                "reference_unavailable",
                "The selected reference or a dependency is missing, changed or invalid. "
                "No partial selection was returned; inspect the pinned library.",
            )

    def instructions(self) -> str:
        """Host context; not a runtime permission boundary or support verdict."""
        return f"""Shared construction library: {self.version}

Begin with an empty studio_find_construction_references query to discover the
actual kinds and metadata values; filters use exact equality, not free-text search.
Do not guess synonymous keys or repeat speculative queries. Read relevant IDs with
studio_read_construction_references to inspect selected
methods, profiles and their dependencies. Match fields are extensible metadata;
infer appropriate physical representations from input, geometry and intended
interaction rather than dispatching by object names or preset task IDs.

Read foundation.workflow and relevant object_structure entries before Blender
modeling when those IDs/kinds are present in the discovered catalog. This knowledge
describes parts, openings, material roles, mechanisms and values derived from the
asset. It is more than a name lookup. Object examples are not an eligibility list:
choose a structurally applicable method even without a same-name record.

Preserve the distinction between upstream source/reference settings, a Studio
integration example and a qualified interaction. Read applicable source/version,
requirements, limitations and evidence before reusing a method. Prefer compatible
upstream structure and configuration. A successful simple fixture does not
calibrate real materials or validate all geometry, robots or interactions.
Methods and example code are optional guidance, not mandatory shape templates.
Example thresholds are not default acceptance criteria. The current
task's necessary appearance, function, loading and independent reload determine
the checks; do not impose unrelated millimetre or all-node-rest conditions.
For ordinary joint motion omit max_speed unless it measures a requested outcome;
use a functional position range when no exact angle was requested. Contact force
limits are optional; a pressure event is not proof of every-sample force continuity.
For containment use whole-object bounds after release/withdrawal rather than a
settled centroid when that function is actually checked. Preserve existing
hold/release/fold evidence and user precision without requiring an entire
interaction demonstration for every new build.
Make geometry, materials and textures from the actual input. Reuse small helpers,
adapt a method or write new code as needed; explain which references helped and
what was changed. New geometry and combined interactions need fresh checks.

Empty search results mean the library lacks that candidate. They do not establish
physical impossibility or authorize silently weakening the requested scene.
Task-local research and implementations follow the project workspace rules.
Do not modify this shared catalog or import/execute code just because a reference
mentions it. Use separately provided native construction tools as appropriate.

Reading a reference selects guidance only. Record the entries actually used,
their pinned identities and the final effective object settings in the saved
scene/task. Dependency closure here describes reference files; runtime assets,
Python dependencies, native validation and benchmark admission are separate.
"""
