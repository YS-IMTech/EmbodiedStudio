"""The ten host checkers of retained native probes, in the order author results list them."""

from collections.abc import Callable
from dataclasses import dataclass
import json
from uuid import uuid4

from embodied_studio.authoring.checks.physics import (
    actuated_liquid_checks,
    contact_checks,
    liquid_checks,
    mechanism_checks,
    motion_checks,
    rigid_interaction_checks,
    slender_checks,
    surface_checks,
    volume_checks,
)
from embodied_studio.authoring.checks.robot import robot_checks
from embodied_studio.authoring.tools.native import evidence_name, probe_outputs
from embodied_studio.json_files import json_text
from embodied_studio.simulation.measurements.node_motion import load_motion_arrays, load_node_arrays
from embodied_studio.tasks.core import safe_path


@dataclass(frozen=True)
class Checker:
    kind: str  # the author-result and evidence name
    operation: str  # the native probe it reads
    evaluate: Callable  # (report, rows, criteria, **arrays) -> result
    validate: Callable  # (criteria) -> criteria, for a construction plan
    nodes: str | None = None  # node arrays it reads: "all", "selected" by the criteria, or "observed" by the plan

    def measure(self, receipt, output, contents, criteria):
        """Evaluate a retained probe's verified outputs against criteria."""
        report = json.loads(contents["report.json"])
        rows = [json.loads(line) for line in contents["samples.jsonl"].splitlines()]
        if self.nodes is None:
            return self.evaluate(report, rows, criteria)
        if self.nodes == "selected":
            arrays = load_motion_arrays(output, receipt, criteria)
        elif self.nodes == "all" or report.get("scene_observation"):
            arrays = load_node_arrays(output, receipt)
        else:
            arrays = None
        return self.evaluate(report, rows, criteria, node_arrays=arrays)

    def check(self, workspace, probe_id, criteria_file):
        """Measure a retained probe against the author's proposed criteria and retain the result as evidence."""
        criteria = self.validate(json.loads(safe_path(workspace.root / "authoring", criteria_file).read_bytes()))
        receipt, output, contents = probe_outputs(workspace, probe_id, self.operation)
        result = self.measure(receipt, output, contents, criteria)
        result.update(id=uuid4().hex, probe_id=probe_id, criteria=criteria, criteria_origin="authoring_proposal")
        with (workspace.root / "evidence" / evidence_name(self.kind, result["id"])).open("x") as stream:
            stream.write(json_text(result))
        return result


CHECKERS = {
    checker.kind: checker
    for checker in (
        Checker("motion", "probe", motion_checks.evaluate_motion, motion_checks.validate_criteria),
        Checker(
            "actuated_liquid",
            "probe-actuated-liquid",
            actuated_liquid_checks.evaluate_actuated_liquid,
            actuated_liquid_checks.validate_criteria,
        ),
        Checker(
            "rigid_interaction",
            "probe-mechanism",
            rigid_interaction_checks.evaluate_rigid_interaction,
            rigid_interaction_checks.validate_criteria,
        ),
        Checker("robot", "probe-robot", robot_checks.evaluate_robot, robot_checks.validate_criteria, nodes="observed"),
        Checker(
            "contact", "probe-contact", contact_checks.evaluate_contact, contact_checks.validate_criteria, nodes="all"
        ),
        Checker("slender", "probe-slender", slender_checks.evaluate_slender, slender_checks.validate_criteria),
        Checker(
            "volume", "probe-volume", volume_checks.evaluate_volume, volume_checks.validate_criteria, nodes="selected"
        ),
        Checker("liquid", "probe-liquid", liquid_checks.evaluate_liquid, liquid_checks.validate_criteria),
        Checker(
            "surface",
            "probe-surface",
            surface_checks.evaluate_surface,
            surface_checks.validate_criteria,
            nodes="selected",
        ),
        Checker(
            "mechanism", "probe-mechanism", mechanism_checks.evaluate_mechanism, mechanism_checks.validate_criteria
        ),
    )
}


def result_key(kind):
    """The author-result key that lists one kind's checks."""
    return kind + "_checks"
