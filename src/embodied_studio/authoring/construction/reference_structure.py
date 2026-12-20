"""Reference-specific geometry intent, not a catalogue of permitted shapes.

This records the author's interpretation. Hashes and object coverage establish
provenance, not similarity or successful physical interaction.
"""

from __future__ import annotations

import json

from embodied_studio.authoring.review.evidence.evidence_reader import IMAGE_SUFFIXES
from embodied_studio.simulation.physics.physics import require_fields
from embodied_studio.tasks.core import file_hash, safe_path


def validate_structure(value, appearance_ids):
    require_fields(value, "features uncertainties", "reference structure")
    if not isinstance(value["features"], list) or not value["features"]:
        raise ValueError("Record the main reference geometry before building")
    seen = set()
    for item in value["features"]:
        require_fields(
            item,
            "id requirement_id reference_image reference_sha256 observation certainty "
            "objects representation verification",
            "reference feature",
        )
        for key in ("id", "requirement_id", "reference_image", "reference_sha256", "observation", "verification"):
            if not isinstance(item[key], str) or not item[key].strip():
                raise ValueError(f"Reference feature requires {key}")
        if item["id"] in seen or item["requirement_id"] not in appearance_ids:
            raise ValueError("Use unique reference features linked to main appearance requirements")
        seen.add(item["id"])
        if item["certainty"] not in {"visible", "inferred"}:
            raise ValueError("Distinguish visible structure from inferred hidden geometry")
        if item["representation"] not in {"contact_geometry", "visual_surface"}:
            raise ValueError("Identify which structures participate in contact")
        if (
            not isinstance(item["objects"], list)
            or not item["objects"]
            or any(not isinstance(s, str) or not s.strip() for s in item["objects"])
        ):
            raise ValueError("Name the intended editable objects for each feature")
    if not isinstance(value["uncertainties"], list) or any(
        not isinstance(s, str) or not s.strip() for s in value["uncertainties"]
    ):
        raise ValueError("List reference uncertainty; never silently invent hidden structure")


def verify_sources(workspace, value):
    for feature in value["features"]:
        path = safe_path(workspace.root, feature["reference_image"])
        if not path.resolve().is_relative_to((workspace.root / "inputs").resolve()):
            raise ValueError("Reference geometry must cite retained input images")
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError("Reference feature must cite an image")
        if file_hash(path) != feature["reference_sha256"]:
            raise ValueError("Reference image changed after structure interpretation")


def verify_objects(workspace, value, build):
    verify_sources(workspace, value)
    path = workspace.root / build["directory"] / "output/scene.json"
    objects = {item["name"]: item for item in json.loads(path.read_text())["objects"]}
    for feature in value["features"]:
        missing = set(feature["objects"]) - objects.keys()
        if missing:
            raise ValueError(f"Missing reference geometry {feature['id']}: {sorted(missing)}")
        if feature["representation"] == "contact_geometry" and any(
            objects[name]["type"] != "MESH" for name in feature["objects"]
        ):
            raise ValueError("Contact features require actual mesh objects, not labels or empty guides")
    return {
        "features": len(value["features"]),
        "status": "object_coverage_verified",
        "scope": "Provenance and object existence only; native contact and visual review remain required",
    }
