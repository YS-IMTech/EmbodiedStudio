"""Bounded, requirement-oriented views of an immutable task review.

The inventory is an audit, not model evidence. Each supplied file, JSON value
or line range is identified explicitly. A subsequent packet can consume pending
material without rewriting the original review or concatenating all files.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

from embodied_studio.authoring.review.critics.review_catalog import LINE_RANGE, ReviewCatalog, catalog_view
from embodied_studio.authoring.review.evidence.evidence_reader import (
    IMAGE_SUFFIXES,
    TEXT_SUFFIXES,
    encode,
    evidence_reader,
    json_pointer,
    pointer_part,
)
from embodied_studio.authoring.review.evidence.sources import NATIVE_RECEIPT, PLATFORM_RUNTIME
from embodied_studio.authoring.review.quality_policy import DOMAINS
from embodied_studio.authoring.tools.media import VIDEO_SUFFIXES

MAX_TEXT_BYTES = 384 * 1024
MAX_IMAGES = 8
# Encoded bytes of one unit, of a value supplied unsplit, of a whole JSON original and of a whole text original.
UNIT_BYTES, SPLIT_BYTES, WHOLE_JSON_BYTES, WHOLE_TEXT_BYTES = 16000, 24000, 48000, 96000
# Bytes of already-read material resent for comparison, for requested JSON selections and for claimed context each.
COMPARISON_BYTES = 32 * 1024
INVENTORY_NAME = "evidence-inventory.json"
SELECTION_NAME = "editable/inputs/instruction-selection.json"
# Build and task bindings: projected by key, and read whole up to WHOLE_TEXT_BYTES when requested.
BINDING_RECORDS = ("evidence/build.json", "task/task.json")


def transport_bytes(packet, schema, instructions):
    return len(
        encode(
            {
                "baseInstructions": instructions,
                "input": [{"type": "text", "text": encode(packet)}],
                "outputSchema": schema,
            }
        ).encode()
    )


@dataclass
class CriticPacket:
    packet: dict
    schema: dict
    requirements: dict
    available: dict
    images: list[str]
    inventory: dict
    text_bytes: int
    supplied_units: list[str]
    pending_units: list[str]
    requested_units: dict[str, list[str]]


def build_packet(
    directory,
    review,
    requirements,
    previous,
    *,
    domains,
    instructions,
    schema_factory,
    max_image_bytes,
    additional_evidence=(),
    consumed=(),
    focus_sources=(),
    batch_index=0,
    completed_batches=(),
    claim_sources=None,
    related_review_findings=(),
    investigation_tasks=(),
    catalog_page=0,
    request_diagnostics=(),
):
    """Build one bounded view; consumed IDs mean successfully reviewed earlier.

    Domains and source requests restrict *review scope*, not task requirements.
    Large JSON is split at exact values; oversized source uses exact line ranges.
    Unselected raw arrays are explicitly optional unless a finding requests them.
    """
    return PacketBuilder(
        directory,
        review,
        requirements,
        previous,
        domains=domains,
        instructions=instructions,
        schema_factory=schema_factory,
        additional_evidence=additional_evidence,
        consumed=consumed,
        focus_sources=focus_sources,
        batch_index=batch_index,
        completed_batches=completed_batches,
        claim_sources=claim_sources,
        related_review_findings=related_review_findings,
        investigation_tasks=investigation_tasks,
        catalog_page=catalog_page,
        request_diagnostics=request_diagnostics,
        max_image_bytes=max_image_bytes,
    ).build()


class PacketBuilder:
    """One bounded packet: setup and the catalog here, then build() reads, orders and supplies units."""

    def __init__(
        self,
        directory,
        review,
        requirements,
        previous,
        *,
        domains,
        instructions,
        schema_factory,
        additional_evidence,
        consumed,
        focus_sources,
        batch_index,
        completed_batches,
        claim_sources,
        related_review_findings,
        investigation_tasks,
        catalog_page,
        request_diagnostics,
        max_image_bytes,
    ):
        domains = tuple(domains)
        if not domains or not set(domains) <= set(DOMAINS):
            raise ValueError("Unknown or empty task quality scope")
        self.files, self.extras, self.checked = evidence_reader(directory, review, additional_evidence)
        self.explicit_focus = set(focus_sources)
        self.defect_sources = {
            source.split("#", 1)[0]
            for finding in previous
            if finding.get("domain") in domains
            and finding.get("status") != "satisfied"
            and finding.get("evidence_state") == "implementation_defect"
            for source in finding.get("evidence", ())
            if isinstance(source, str)
        }
        self.claim_sources = None if claim_sources is None else set(claim_sources)
        self.consumed, self.focus_sources = set(consumed), set(focus_sources) | (self.claim_sources or set())
        self.audit = {name: {"supplied": False, "reason": "outside_selected_checks"} for name in sorted(self.files)}
        self.selected_prefix = None
        if SELECTION_NAME in self.files:
            selected = review.get("task_input_revision") or (
                json.loads(self.checked(SELECTION_NAME)).get("selection", {})
            )
            selected_id = selected.get("id")
            if isinstance(selected_id, str) and selected_id and "/" not in selected_id:
                self.selected_prefix = f"editable/inputs/task-requests/{selected_id}/package/"
        build = json.loads(self.checked("evidence/build.json")) if "evidence/build.json" in self.files else {}
        self.script = Path(build.get("script", "")).name
        self.review, self.previous, self.domains = review, previous, domains
        self.instructions, self.schema_factory = instructions, schema_factory
        self.completed_batches, self.max_image_bytes = completed_batches, max_image_bytes
        self.units, self.seen, self.exact_requests = [], {}, {}
        self.catalog(
            requirements, batch_index, related_review_findings, investigation_tasks, catalog_page, request_diagnostics
        )

    def build(self):
        """Read, order and supply units; return the packet and its audit."""
        self.prior_findings()
        self.admit()
        ordered = self.order_units()
        self.prior_scope()
        self.emit(ordered)
        return self.finish()

    def catalog(
        self, requirements, batch_index, related_review_findings, investigation_tasks, catalog_page, request_diagnostics
    ):
        """Start the packet around the paginated availability catalog."""
        self.sources, self.available, self.quote_sources = {}, {}, dict(requirements)
        # Decoded frame IDs are supplied beside their originals, not inserted into
        # the frozen availability pages. Adding a derived view must not shift a
        # previously requested page and hide original entries behind a moved cursor.
        catalog = ReviewCatalog(
            {
                name: digest
                for name, digest in self.files.items()
                if self.extras.get(name, {}).get("role") not in {"decoded_video_frame", "video_frame_provenance"}
            },
            self.checked,
        )
        catalog_pages = catalog.pages(self.classify, self.domains, TEXT_SUFFIXES | IMAGE_SUFFIXES | VIDEO_SUFFIXES)
        self.packet = {
            "task_digest": self.review["task"]["digest"],
            "review_digest": self.review["digest"],
            "requirements": dict(requirements),
            "domains": list(self.domains),
            "sources": self.sources,
            "evidence_index": self.available,
            "prior_findings_to_recheck": [],
            "related_review_findings": list(related_review_findings)[:8],
            "investigation_tasks": list(investigation_tasks),
            "evidence_catalog": catalog_view(catalog_pages, catalog_page),
            "read_request_diagnostics": list(request_diagnostics)[-16:],
            "basic_runtime_qualification": {"host_checked": True, "scope": "basic_runtime_only_not_task_quality"},
            "coverage": {
                "batch_index": batch_index,
                "material_omissions": [],
                "pending_material": [],
                "previously_reviewed": {"unit_count": len(self.consumed)},
                "inventory": {
                    "file": INVENTORY_NAME,
                    "supplied_to_model": False,
                    "file_count": len(self.files),
                    "kind": "generated_delivery_audit",
                    "contains_additional_originals": False,
                    "discovery_interface": "evidence_catalog",
                    "semantics": "Per-call routing/coverage audit, not hidden task evidence. "
                    "Discover originals through the supplied paginated catalog.",
                },
                "semantics": (
                    "Only evidence_index content/images are supplied in this call. Exact JSON pointers and "
                    "line ranges are partial file views. Inventory paths, hashes, prior advice and author "
                    "prose do not prove original evidence was read, tests executed, or physical success. "
                    "Previously reviewed units were consumed by separate recorded calls, not by this session. "
                    "Pending material is a PLATFORM delivery issue, not absent evidence or an author defect. "
                    "Judge only this batch's affected scope; preserve prior findings you cannot recheck. "
                    "Request specific source IDs for additional evidence; do not demand every optional array."
                ),
            },
            "limits": {
                "text_envelope_bytes": MAX_TEXT_BYTES,
                "image_count": MAX_IMAGES,
                "image_source_bytes": self.max_image_bytes,
            },
        }

    def classify(self, name):
        """Common checks plus the selected task, not one lexicographic file list."""
        path, label = Path(name), Path(name).name.lower()
        if name in self.extras:
            item = self.extras[name]
            return set(item["domains"]), item.get("role", "supporting_original"), 1, True, False
        if name == SELECTION_NAME:
            return set(DOMAINS), "selection", 0, True, False
        if self.selected_prefix and name.startswith(self.selected_prefix):
            if "contract" in label or label == "task.yaml":
                return set(DOMAINS), "selected_task_requirement", 0, True, True
            if path.suffix.lower() in IMAGE_SUFFIXES:
                return {"input_fidelity", "observations"}, "selected_task_reference", 1, True, False
            return {"input_fidelity", "physical_capabilities", "portability"}, "input_support", 5, False, False
        if name.startswith("task/"):
            if "/Robots/" in name:
                return {"portability"}, "robot_resource", 8, False, False
            if path.name.startswith("test_"):
                return {"scoring", "control_and_budget"}, "scorer_test_source", 1, True, False
            if name == "task/task.json":
                return set(DOMAINS), "runtime_binding", 1, True, False
            if name == "task/construction.json":
                return {"input_fidelity", "physical_capabilities", "portability"}, "build_binding", 1, True, False
            if "/camera/" in name:
                return {"observations", "input_fidelity"}, "camera_configuration", 1, True, False
            if path.suffix == ".py":
                return {"scoring", "physical_capabilities", "control_and_budget"}, "task_source", 1, True, False
            return set(DOMAINS), "task_configuration", 2, True, False
        if name.startswith(PLATFORM_RUNTIME):
            return {"scoring", "control_and_budget", "portability"}, "qualified_runtime_source", 1, True, False
        if name.startswith("evidence/quality-indexed/"):
            # This catalog makes originals discoverable. It is not a mandate to
            # read every array or a claim that any indexed experiment passed.
            if label == "index.json":
                return set(DOMAINS), "indexed_originals_catalog", 2, True, False
            return set(DOMAINS), "indexed_supporting_original", 5, False, False
        if name.startswith("evidence/rule-checks/"):
            return {"scoring", "control_and_budget"}, "executed_scorer_checks", 1, True, False
        if name in {"evidence/build.json", "evidence/candidate.json", "evidence/probe.json"}:
            return (
                {"input_fidelity", "physical_capabilities", "portability"},
                "build_and_native_binding",
                1,
                True,
                False,
            )
        if name == NATIVE_RECEIPT:
            return set(DOMAINS), "native_runtime_measurement", 1, True, False
        if (
            name.startswith("evidence/task-runtime/output/")
            and "camera-" in label
            and path.suffix.lower() in IMAGE_SUFFIXES
        ):
            return {"observations"}, "native_camera", 1 if "initial-" in label else 3, True, False
        if name.startswith("editable/source/") and "/inputs/" not in name:
            current = path.name == self.script or ("physics" in label or "robot_layout" in label)
            return (
                {"input_fidelity", "physical_capabilities", "portability"},
                "editable_scene_source",
                1 if current else 6,
                current,
                False,
            )
        if name.startswith("editable/build-tools/"):
            return {"portability"}, "editable_build_tool", 2, True, False
        if name.startswith("evidence/construction/") or name.startswith("evidence/observation/"):
            essential = name in {"evidence/observation/report.json", "evidence/construction/reset-receipt.json"}
            return (
                {"physical_capabilities", "input_fidelity", "portability"},
                "native_construction",
                3,
                essential,
                False,
            )
        if "/_scene3d/" in name and label == "scene.json":
            return {"input_fidelity", "physical_capabilities"}, "scene_geometry", 4, False, False
        if name.startswith("evidence/appearance-critic/"):
            return {"input_fidelity"}, "prior_advice_not_native_proof", 9, False, False
        return set(DOMAINS), "available_support", 7, False, False

    def fits(self):
        return (
            transport_bytes(self.packet, self.schema_factory(self.quote_sources, self.available), self.instructions)
            <= MAX_TEXT_BYTES - 14000
        )

    def prior_findings(self):
        """Recheck this scope's prior findings first, compacting their verbose prose."""
        # Current finding identity and requirement belong ahead of raw payload.
        # Keep complete advice in the audit; verbose old prose is not new evidence.
        self.prior_audit = [item for item in self.previous if item.get("domain") in self.domains]
        omitted_prior, compacted_prior = [], []
        for item in self.prior_audit:
            compact = dict(item)
            for key, limit in (("observation", 512), ("repair_hint", 256)):
                if isinstance(compact.get(key), str) and len(compact[key]) > limit:
                    compact[key] = compact[key][:limit]
                    compact[key + "_truncated"] = True
            self.packet["prior_findings_to_recheck"].append(compact)
            if len(encode(encode(self.packet["prior_findings_to_recheck"])).encode()) > 24 * 1024 or not self.fits():
                self.packet["prior_findings_to_recheck"].pop()
                omitted_prior.append(item.get("id"))
            elif compact != item:
                compacted_prior.append(item.get("id"))
        self.packet["coverage"].update(
            prior_findings_omitted=len(omitted_prior),
            prior_finding_ids_omitted=omitted_prior[:24],
            prior_finding_ids_compacted=compacted_prior,
            prior_findings_semantics="Identity, exact requirement and needed paths are prior advice, not raw proof. "
            "Complete original findings remain in the audit inventory.",
        )
        if not self.fits():
            raise ValueError("Task critic requirements exceed the bounded packet; no inference started")

    def unit(
        self,
        name,
        text,
        *,
        suffix="",
        pointer=None,
        lines=None,
        array_slice=None,
        object_keys=None,
        string_slice=None,
        essential=True,
        requirement=False,
        role="",
        priority=1,
        relevant=(),
    ):
        source_id = name + suffix
        entry = {
            "file": name,
            "sha256": self.files[name],
            "supplied": True,
            "role": role,
            "domains": sorted(relevant),
            "coverage": "whole_image" if text is None else "whole_file",
        }
        if pointer is not None:
            entry.update(coverage="exact_json_value", json_pointer=pointer)
        if lines is not None:
            entry.update(coverage="exact_line_range", lines=lines)
        if array_slice is not None:
            entry.update(coverage="exact_json_array_slice", array_slice=array_slice)
        if object_keys is not None:
            entry.update(coverage="exact_json_object_subset", object_keys=object_keys)
        if string_slice is not None:
            entry.update(
                coverage="exact_json_string_slice", string_slice=string_slice, index_unit="unicode_code_points"
            )
        if name in self.extras:
            entry.update(
                provenance=self.extras[name]["provenance"],
                binding=self.extras[name].get("binding"),
                qualification_binding="hash_bound_original"
                if self.extras[name].get("binding")
                else "support_only_not_qualification_or_execution_proof",
            )
        self.units.append(
            {
                "id": source_id,
                "text": text,
                "entry": entry,
                "essential": essential,
                "requirement": requirement,
                "priority": priority,
            }
        )

    def project_string(self, name, value, pointer, info, first=0, last=None):
        relevant, role, priority, required, requirement = info
        last = len(value) if last is None else last
        while first < last:
            # Bound the escaped transport text, not only its unescaped length.
            low, high = first + 1, min(last, first + UNIT_BYTES)
            end = low
            while low <= high:
                middle = (low + high) // 2
                if len(encode(encode(value[first:middle]))) <= UNIT_BYTES:
                    end, low = middle, middle + 1
                else:
                    high = middle - 1
            self.unit(
                name,
                encode(value[first:end]),
                suffix=f"#{pointer}@chars:{first}:{end}",
                pointer=pointer,
                string_slice=[first, end],
                essential=required,
                requirement=requirement,
                role=role,
                priority=priority,
                relevant=relevant,
            )
            first = end

    def project(self, name, value, pointer, info, *, essential=None):
        relevant, role, priority, required, requirement = info
        required = required if essential is None else essential
        if not required:
            self.audit[name].setdefault("optional_json_scope_not_supplied", []).append(pointer)
            return
        text = encode(value)
        if len(encode(text)) > SPLIT_BYTES and isinstance(value, str):
            self.project_string(name, value, pointer, (relevant, role, priority, required, requirement))
        elif len(encode(text)) > SPLIT_BYTES and isinstance(value, dict):
            chunk, size, start = {}, 0, 0

            def flush(end):
                if chunk:
                    self.unit(
                        name,
                        encode(chunk),
                        suffix=f"#{pointer}@keys:{start}:{end}",
                        pointer=pointer,
                        object_keys=list(chunk),
                        essential=required,
                        requirement=requirement,
                        role=role,
                        priority=priority,
                        relevant=relevant,
                    )

            for index, (key, item) in enumerate(value.items()):
                item_size = len(encode(encode({key: item})))
                if item_size > UNIT_BYTES:
                    flush(index)
                    chunk, size, start = {}, 0, index + 1
                    self.project(name, item, pointer + "/" + pointer_part(key), info, essential=required)
                else:
                    if chunk and size + item_size > UNIT_BYTES:
                        flush(index)
                        chunk, size, start = {}, 0, index
                    chunk[key] = item
                    size += item_size
            flush(len(value))
        elif len(encode(text)) > SPLIT_BYTES and isinstance(value, list):
            start, chunk, size = 0, [], 0
            for index, item in enumerate(value):
                item_size = len(encode(encode(item)))
                if chunk and size + item_size > UNIT_BYTES:
                    self.unit(
                        name,
                        encode(chunk),
                        suffix=f"#{pointer}@{start}:{index}",
                        pointer=pointer,
                        array_slice=[start, index],
                        essential=required,
                        requirement=requirement,
                        role=role,
                        priority=priority,
                        relevant=relevant,
                    )
                    start, chunk, size = index, [], 0
                chunk.append(item)
                size += item_size
            if chunk:
                self.unit(
                    name,
                    encode(chunk),
                    suffix=f"#{pointer}@{start}:{len(value)}",
                    pointer=pointer,
                    array_slice=[start, len(value)],
                    essential=required,
                    requirement=requirement,
                    role=role,
                    priority=priority,
                    relevant=relevant,
                )
        else:
            self.unit(
                name,
                text,
                suffix="#" + pointer,
                pointer=pointer,
                essential=required,
                requirement=requirement,
                role=role,
                priority=priority,
                relevant=relevant,
            )

    def admit(self):
        """Read each original in request order, or record why it is not read."""
        requested_files = {name.split("#", 1)[0] for name in self.focus_sources}
        explicit_files = {name.split("#", 1)[0] for name in self.explicit_focus}
        missing_files = {
            name.split("#", 1)[0]
            for finding in self.previous
            if finding.get("domain") in self.domains and finding.get("evidence_state") == "existing_not_supplied"
            for name in finding.get("needed_evidence", ())
            if isinstance(name, str)
        }
        # Select an explicitly requested original before an equal-content optional
        # alias. Otherwise the alias can be skipped as previously consumed while
        # deduplication also drops the requested image from this actual call.
        # Authoritative requirements retain precedence so their quote binding stays
        # stable even if a request names an identical editable copy.
        for name in sorted(
            self.files,
            key=lambda n: (
                not self.classify(n)[4],
                n not in missing_files,
                n not in explicit_files,
                n not in requested_files,
                self.classify(n)[2],
                n,
            ),
        ):
            info = self.classify(name)
            relevant, role, priority, essential, requirement = info
            originally_essential = essential
            requested = name in self.focus_sources or any(n.startswith(name + "#") for n in self.focus_sources)
            self.audit[name].update(domains=sorted(relevant), role=role, essential=essential)
            if not relevant.intersection(self.domains) and not requested:
                continue
            if requested:
                # A fresh critic read request takes precedence over the broad
                # planned claim. Otherwise previously planned raw arrays can
                # starve the very original needed to resolve the current finding.
                urgent = name in self.explicit_focus or any(n.startswith(name + "#") for n in self.explicit_focus)
                info = (set(self.domains), role, -1 if urgent else 0, True, requirement)
                relevant, role, priority, essential, requirement = info
            if self.defect_sources and (
                role in {"task_source", "scorer_test_source"}
                or name in self.defect_sources
                and role == "qualified_runtime_source"
            ):
                # Review the repaired implementation and counterexample before
                # unrelated large measurements requested for another finding.
                # Otherwise a first repair recheck can receive test results but
                # none of the code it must compare, wasting a supplemental turn.
                # Include the task's detector/scorer integration, not only the
                # single file named by the previous counterexample.
                info = (set(self.domains), role, -2, True, requirement)
                relevant, role, priority, essential, requirement = info
                requested = True
            if self.claim_sources is not None and not requested and not requirement:
                self.audit[name]["reason"] = "outside_selected_claim"
                continue
            if priority >= 7 and not requested:
                self.audit[name]["reason"] = "optional_not_requested"
                continue
            suffix = Path(name).suffix.lower()
            if suffix not in TEXT_SUFFIXES | IMAGE_SUFFIXES:
                self.audit[name]["reason"] = "binary_not_directly_consumable"
                continue
            if self.files[name] in self.seen:
                self.audit[name].update(reason="identical_content", alias_of=self.seen[self.files[name]])
                continue
            data = self.checked(name)
            self.audit[name]["bytes"] = len(data)
            self.seen[self.files[name]] = name
            if suffix in IMAGE_SUFFIXES:
                self.read_image(name, info, requested)
                continue
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                self.audit[name]["reason"] = "not_utf8"
                continue
            # Exact requested views come first. They are all that is read of an
            # original that is not requested whole, when a claim scope is set or
            # the original is not essential.
            exact_only = (self.claim_sources is not None or not originally_essential) and name not in self.focus_sources
            if self.read_lines(name, text, info, exact_only):
                continue
            if suffix == ".json" and self.read_pointers(name, text, info, exact_only):
                continue
            if not self.read_runtime(name, text, info, requested):
                self.read_large(name, suffix, text, info)

    def read_image(self, name, info, requested):
        """Supply an image unless it is an unrequested texture."""
        relevant, role, priority, essential, _ = info
        if (
            name not in self.extras
            and role not in {"selected_task_reference", "native_camera", "native_construction"}
            and not requested
        ):
            self.audit[name]["reason"] = "texture_or_unrequested_image"
            return
        self.unit(name, None, role=role, priority=priority, essential=essential, relevant=relevant)

    def read_lines(self, name, text, info, exact_only):
        """Read requested line ranges; True when nothing more of this original is read."""
        _, role, priority, _, _ = info
        requested_lines = [n.split("#", 1)[1] for n in self.focus_sources if n.startswith(name + "#L")]
        if not requested_lines:
            return False
        lines = text.splitlines(keepends=True)
        for fragment in requested_lines:
            match = LINE_RANGE.fullmatch(fragment)
            if not match:
                raise ValueError("Invalid requested source line range")
            first, last = map(int, match.groups())
            if not first <= last <= len(lines):
                raise ValueError("Requested source line range is outside the original")
            first_unit = len(self.units)
            selected_text = "".join(lines[first - 1 : last])
            if len(encode(selected_text)) <= SPLIT_BYTES:
                self.unit(
                    name,
                    selected_text,
                    suffix="#" + fragment,
                    lines=[first, last],
                    essential=True,
                    role=role,
                    priority=priority,
                    relevant=set(self.domains),
                )
            else:
                # Preserve original line coordinates and map the requested
                # range to its bounded units. Otherwise an oversized exact
                # range can remain pending forever even after its individual
                # lines were delivered by a separate whole-file request.
                start, chunk, size = first, [], 0
                for index in range(first, last + 1):
                    line = lines[index - 1]
                    length = len(encode(line))
                    if chunk and size + length > UNIT_BYTES:
                        self.unit(
                            name,
                            "".join(chunk),
                            suffix=f"#L{start}-L{index - 1}",
                            lines=[start, index - 1],
                            essential=True,
                            role=role,
                            priority=priority,
                            relevant=set(self.domains),
                        )
                        start, chunk, size = index, [], 0
                    chunk.append(line)
                    size += length
                if chunk:
                    self.unit(
                        name,
                        "".join(chunk),
                        suffix=f"#L{start}-L{last}",
                        lines=[start, last],
                        essential=True,
                        role=role,
                        priority=priority,
                        relevant=set(self.domains),
                    )
            self.exact_requests[name + "#" + fragment] = [item["id"] for item in self.units[first_unit:]]
        return exact_only

    def read_pointers(self, name, text, info, exact_only):
        """Read requested JSON values, then the original whole if it is requested; True when it is done."""
        relevant, role, priority, _, requirement = info
        requested_pointers = [
            n.split("#", 1)[1] for n in self.focus_sources if n.startswith((name + "#/", name + "#@"))
        ]
        if requested_pointers:
            value = json.loads(text)
            for fragment in requested_pointers:
                pointer = fragment.split("@", 1)[0]
                first_unit = len(self.units)
                selected = json_pointer(value, pointer)
                if "@" in fragment:
                    selector = fragment.split("@", 1)[1]
                    if selector.startswith("chars:"):
                        first, last = map(int, selector.removeprefix("chars:").split(":"))
                        if not isinstance(selected, str) or not 0 <= first < last <= len(selected):
                            raise ValueError("Requested string slice is outside the original")
                        self.project_string(
                            name, selected, pointer, (set(self.domains), role, priority, True, False), first, last
                        )
                        self.exact_requests[name + "#" + fragment] = [item["id"] for item in self.units[first_unit:]]
                        continue
                    keys = selector.startswith("keys:")
                    first, last = map(int, selector.removeprefix("keys:").split(":"))
                    selected_keys = list(selected)[first:last] if keys else None
                    part = {key: selected[key] for key in selected_keys} if keys else selected[first:last]
                    if len(encode(encode(part))) <= SPLIT_BYTES:
                        self.unit(
                            name,
                            encode(part),
                            suffix="#" + fragment,
                            pointer=pointer,
                            array_slice=None if keys else [first, last],
                            object_keys=selected_keys,
                            essential=True,
                            role=role,
                            priority=priority,
                            relevant=set(self.domains),
                        )
                    else:
                        # Preserve original indices/keys when a requested slice
                        # itself needs multiple bounded views.
                        indices = selected_keys if keys else range(first, last)
                        for index in indices:
                            self.project(
                                name,
                                selected[index],
                                pointer + "/" + pointer_part(index),
                                (set(self.domains), role, priority, True, False),
                            )
                else:
                    self.project(name, selected, pointer, (set(self.domains), role, priority, True, False))
                self.exact_requests[name + "#" + fragment] = [item["id"] for item in self.units[first_unit:]]
            if exact_only:
                return True
            # Additional context is still selected normally; exact IDs are
            # deduplicated before packing.
        if name not in self.explicit_focus:
            return False
        # Direct whole-original requests override metadata projections,
        # including all build-source bindings needed for provenance.
        # Larger originals still use the same bounded paging.
        whole_limit = WHOLE_TEXT_BYTES if name in BINDING_RECORDS else WHOLE_JSON_BYTES
        if len(encode(text)) <= whole_limit:
            self.unit(
                name, text, essential=True, requirement=requirement, role=role, priority=priority, relevant=relevant
            )
        else:
            self.project(name, json.loads(text), "", info)
        self.audit[name]["reason"] = "explicit_whole_json_request"
        return True

    def read_runtime(self, name, text, info, requested):
        """Project the task-runtime receipt by result field, or a binding record by key; False for others."""
        role = info[1]
        if name == NATIVE_RECEIPT:
            value = json.loads(text)
            for key, item in value.items():
                if key == "result":
                    for field, result in item.items():
                        field_domains = (
                            {"observations"}
                            if "camera" in field or field == "recordings"
                            else {"input_fidelity", "physical_capabilities"}
                            if "scene_state" in field
                            else {"scoring"}
                            if "scoring" in field
                            else {"control_and_budget", "physical_capabilities"}
                            if "robot" in field or field in {"control_checks", "explicit_hold", "control_roster"}
                            else set(DOMAINS)
                        )
                        if not field_domains.intersection(self.domains):
                            continue
                        important = not ("scene_state" in field or field.endswith("_robots"))
                        if field == "control_checks":
                            for index, check in enumerate(result):
                                for key2, value2 in check.items():
                                    if key2 not in {"start", "end"}:
                                        self.project(
                                            name, value2, f"/result/control_checks/{index}/{pointer_part(key2)}", info
                                        )
                            continue
                        self.project(
                            name, result, "/result/" + pointer_part(field), (field_domains, role, 1, important, False)
                        )
                elif key not in {"log_tail", "task_files", "runtime_files", "artifacts"}:
                    self.project(name, item, "/" + pointer_part(key), info)
        elif name in BINDING_RECORDS:
            for key, item in json.loads(text).items():
                important = key not in {"files", "shared_assets", "sources", "scene"}
                if key == "sources" and self.script:
                    for source, digest in item.items():
                        if Path(source).name == self.script:
                            self.project(name, digest, "/sources/" + pointer_part(source), info)
                    continue
                if important or requested:
                    self.project(name, item, "/" + pointer_part(key), info)
        else:
            return False
        self.audit[name]["reason"] = "json_projection"
        return True

    def read_large(self, name, suffix, text, info):
        """Project large JSON by value, page other large text by lines, or supply the original whole."""
        relevant, role, priority, essential, requirement = info
        if suffix == ".json" and len(encode(text)) > WHOLE_JSON_BYTES:
            self.project(name, json.loads(text), "", info)
            self.audit[name]["reason"] = "json_projection"
        elif len(encode(text)) > WHOLE_TEXT_BYTES and not requirement:
            lines = text.splitlines(keepends=True)
            start, chunk = 1, ""
            for index, line in enumerate(lines, 1):
                if chunk and len(encode(chunk + line)) > 32000:
                    self.unit(
                        name,
                        chunk,
                        suffix=f"#L{start}-L{index - 1}",
                        lines=[start, index - 1],
                        essential=essential,
                        role=role,
                        priority=priority,
                        relevant=relevant,
                    )
                    start, chunk = index, ""
                chunk += line
            if chunk:
                self.unit(
                    name,
                    chunk,
                    suffix=f"#L{start}-L{len(lines)}",
                    lines=[start, len(lines)],
                    essential=essential,
                    role=role,
                    priority=priority,
                    relevant=relevant,
                )
        else:
            self.unit(
                name,
                text,
                essential=essential,
                requirement=requirement,
                role=role,
                priority=priority,
                relevant=relevant,
            )

    def order_units(self):
        """Packing order: requirements, the reference/candidate pair, comparisons, the rest, then repeated images."""
        # Interleave originals within a role so every requested array gets a turn.
        roles = {}
        for value in self.units:
            roles.setdefault((value["priority"], value["entry"]["role"], value["entry"]["file"]), []).append(value)
        ordered = []
        for priority in sorted({key[0] for key in roles}):
            groups = [values for key, values in sorted(roles.items()) if key[0] == priority]
            for index in range(max(map(len, groups))):
                ordered.extend(values[index] for values in groups if index < len(values))
        ordered = list({item["id"]: item for item in reversed(ordered)}.values())[::-1]
        self.by_id = {item["id"]: item for item in self.units}
        self.requested_recomparisons, recompare_bytes, self.recompare_omissions = [], 0, []
        for request in sorted(
            {
                name
                for finding in self.previous
                if finding.get("domain") in self.domains and finding.get("evidence_state") == "existing_not_supplied"
                for name in finding.get("needed_evidence", ())
                if name in self.explicit_focus
            }
        ):
            # A compact requested JSON subtree may consist of several already-read
            # array/object slices. The next independent reader needs those actual
            # values together, not just their status keys or an inventory saying
            # another reader saw them. Keep the group atomic and bounded; large
            # logs still advance through ordinary paging.
            selected = self.exact_requests.get(request, [request] if request in self.by_id else [])
            if not selected or not set(selected) <= self.consumed:
                continue
            views = [self.by_id[name] for name in selected]
            if any(
                v["text"] is None or "lines" in v["entry"] or Path(v["entry"]["file"]).suffix.lower() != ".json"
                for v in views
            ):
                continue
            fresh = [v for v in views if v["id"] not in self.requested_recomparisons]
            size = sum(len(encode({"source": v["id"], "text": v["text"], "entry": v["entry"]}).encode()) for v in fresh)
            if recompare_bytes + size > COMPARISON_BYTES:
                self.recompare_omissions.append(request)
                self.packet["read_request_diagnostics"].append(
                    {
                        "request": request,
                        "status": "comparison_requires_narrower_selection",
                        "reason": f"The already-read JSON selection exceeds the bounded {COMPARISON_BYTES}-byte "
                        "comparison allowance. Its original slices exist; select the relevant "
                        "slice or a narrower JSON pointer. This is not missing native evidence.",
                        "selection_bytes": size,
                        "comparison_limit_bytes": COMPARISON_BYTES,
                        "available_selectors": [
                            {"source": value["id"], "text_bytes": len(encode(value["text"]).encode())}
                            for value in views[:16]
                        ],
                        "additional_selector_count": max(0, len(views) - 16),
                    }
                )
                continue
            self.requested_recomparisons.extend(v["id"] for v in fresh)
            recompare_bytes += size
        self.comparison_context, context_bytes = [], 0
        for value in ordered:
            entry, source_id = value["entry"], value["id"]
            # Independent batches need both sides of a small declared comparison.
            # Retain original verification/configuration values beside paged raw
            # logs; never carry an unbounded transcript, image history or raw trace.
            if (
                source_id not in self.consumed
                or value["requirement"]
                or value["text"] is None
                or "lines" in entry
                or "array_slice" in entry
                or "string_slice" in entry
                or Path(entry["file"]).suffix.lower() == ".jsonl"
                or not self.claim_sources
                or not ({source_id, entry["file"]} & self.claim_sources)
            ):
                continue
            size = len(encode({"source": source_id, "text": value["text"], "entry": entry}).encode())
            if len(self.comparison_context) < 16 and size <= 8 * 1024 and context_bytes + size <= COMPARISON_BYTES:
                self.comparison_context.append(source_id)
                context_bytes += size
        self.comparison_set = set(self.comparison_context) | set(self.requested_recomparisons)
        ordered = [value for value in ordered if value["id"] in self.comparison_set] + [
            value for value in ordered if value["id"] not in self.comparison_set
        ]
        # A finding's already-read visual counterparts may be requested again for
        # comparison. They must not fill every image slot before the missing
        # original is attached. Fresh originals come first; repeated counterparts
        # still use the remaining finite image allowance and stay pending if full.
        repeated_images = {value["id"] for value in ordered if value["text"] is None and value["id"] in self.consumed}
        ordered = [value for value in ordered if value["id"] not in repeated_images] + [
            value for value in ordered if value["id"] in repeated_images
        ]
        # Keep one reference/candidate pair together before filling spare slots.
        # Unchanged references may be repeated for comparison, but remain explicitly
        # supplied originals rather than a remembered visual judgment.
        reference = next(
            (v for v in ordered if v["text"] is None and v["entry"]["role"] == "selected_task_reference"), None
        )
        candidate = next(
            (
                v
                for v in ordered
                if v["text"] is None and v["entry"]["role"] in {"native_camera", "native_construction"}
            ),
            None,
        )
        pair = [v for v in (reference, candidate) if v is not None]
        if len(pair) == 2 and sum(self.audit[v["entry"]["file"]]["bytes"] for v in pair) <= self.max_image_bytes:
            pair_ids = {v["id"] for v in pair}
            self.comparison_set.update(pair_ids)
            ordered = pair + [v for v in ordered if v["id"] not in pair_ids]
        # Exact task requirements define the response schema's valid quotation
        # sources. Urgent measurement requests must not crowd them out and leave
        # a reader unable to preserve a prior finding's requirement identity.
        return [value for value in ordered if value["requirement"]] + [
            value for value in ordered if not value["requirement"]
        ]

    def prior_scope(self):
        """State what completed earlier calls supplied, within a bounded scope list."""
        prior_files = {}
        for source_id in sorted(self.consumed):
            if source_id in self.by_id:
                unit_value = self.by_id[source_id]
                entry = unit_value["entry"]
                value = prior_files.setdefault(
                    entry["file"],
                    {
                        "file": entry["file"],
                        "sha256": entry["sha256"],
                        "role": entry["role"],
                        "source_ids": [],
                        "coverage": set(),
                    },
                )
                value["source_ids"].append(source_id)
                value["coverage"].add(entry["coverage"])
                # Preserve literal dispositions only from exact JSON units which
                # this review already supplied. A configured/not-run report must
                # not become an unread report, or be promoted to executed proof.
                if (
                    unit_value["text"] is not None
                    and Path(entry["file"]).suffix == ".json"
                    and entry.get("json_pointer", "") == ""
                    and not any(key in entry for key in ("lines", "array_slice", "string_slice"))
                ):
                    original = json.loads(unit_value["text"])
                    if isinstance(original, dict):
                        literals = {
                            key: original[key]
                            for key in ("status", "native_simulation", "task_acceptance")
                            if key in original
                            and (
                                original[key] is None
                                or type(original[key]) is bool
                                or isinstance(original[key], str)
                                and len(original[key]) <= 128
                            )
                        }
                        if literals:
                            value.setdefault("previously_supplied_values", []).append(
                                {"source_id": source_id, "values": literals}
                            )
        prior_unit_counts = Counter()
        for item in prior_files.values():
            prior_unit_counts[item["sha256"]] += len(item["source_ids"])
        for item in self.packet["evidence_catalog"]["entries"]:
            count = prior_unit_counts[item["content_id"].removeprefix("sha256:")]
            if count:
                # A compact marker survives even when the separate scope summary
                # cannot fit this file's selectors. Content aliases share bytes,
                # not a claim of physical equivalence or current-call delivery.
                item["prior_delivered_content_units"] = count
        self.packet["evidence_catalog"]["semantics"] += (
            " prior_delivered_content_units counts exact content units supplied to completed earlier "
            "calls in this review; it does not attach them now or establish physical success."
        )
        visible_hashes = {
            item["content_id"].removeprefix("sha256:") for item in self.packet["evidence_catalog"]["entries"]
        }
        relevant_files = {source.split("#", 1)[0] for source in self.focus_sources}
        for finding in self.prior_audit:
            relevant_files.update(
                source.split("#", 1)[0] for source in finding.get("needed_evidence", ()) if isinstance(source, str)
            )
        scope = {
            "files": [],
            "omitted_file_count": 0,
            "completed_batches": [
                {key: item[key] for key in ("domain", "batch", "status", "reported_summary") if key in item}
                for item in list(self.completed_batches)[-3:]
            ],
            "semantics": "These originals were supplied to completed earlier calls, not to this session. "
            "This scope list and prior reviewer summaries are not raw evidence or proof. "
            "Previously supplied values are literal report fields, not host qualification; "
            "configured or not_run does not establish native execution or physical success. "
            "Do not create a new gap merely because this batch omits earlier material. "
            "Request exact originals only when needed for a targeted cross-comparison.",
        }
        for item in sorted(
            prior_files.values(),
            key=lambda item: (
                item["file"] not in relevant_files,
                item["sha256"] not in visible_hashes,
                "whole_image" not in item["coverage"],
                item["file"],
            ),
        ):
            value = {
                **item,
                "coverage": sorted(item["coverage"]),
                "source_ids": item["source_ids"][:8],
                "omitted_unit_ids": max(0, len(item["source_ids"]) - 8),
            }
            scope["files"].append(value)
            if len(encode(encode(scope)).encode()) > 12 * 1024:
                # Keep the exact identity when its many already-read selectors do
                # not fit. Full delivery receipts retain every original unit ID.
                value["source_ids"] = item["source_ids"][:1]
                value["omitted_unit_ids"] = max(0, len(item["source_ids"]) - 1)
            if len(encode(encode(scope)).encode()) > 12 * 1024:
                scope["files"].pop()
                scope["omitted_file_count"] += 1
        self.packet["coverage"]["prior_completed_scope"] = scope

    def emit(self, ordered):
        """Supply units in order while the packet fits; the rest stay pending."""
        self.images, self.total_image_bytes, self.supplied, self.pending = [], 0, [], []
        for value in ordered:
            source_id, entry = value["id"], value["entry"]
            name = entry["file"]
            # A whole projected-file request advances its remaining units. Only an
            # exact unit request asks to re-read already supplied content; otherwise
            # repeating the file request would rewind the cursor on every batch.
            if (
                source_id in self.consumed
                and not value["requirement"]
                and source_id not in self.explicit_focus
                and source_id not in self.comparison_set
            ):
                self.audit[name]["reason"] = "reviewed_in_prior_batch"
                continue
            if not value["essential"] and source_id not in self.focus_sources and name not in self.focus_sources:
                self.audit[name]["reason"] = "optional_not_requested"
                continue
            if value["text"] is None:
                size = self.audit[name]["bytes"]
                if len(self.images) >= MAX_IMAGES or self.total_image_bytes + size > self.max_image_bytes:
                    self.pending.append(source_id)
                    continue
                self.available[source_id] = {**entry, "coverage": "whole_image", "image_index": len(self.images)}
                if not self.fits():
                    del self.available[source_id]
                    self.pending.append(source_id)
                    continue
                self.images.append(name)
                self.total_image_bytes += size
            else:
                self.sources[source_id], self.available[source_id] = value["text"], entry
                if value["requirement"]:
                    self.quote_sources[source_id] = value["text"]
                    self.packet["requirements"][source_id] = {"source_id": source_id}
                if not self.fits():
                    del self.sources[source_id], self.available[source_id]
                    if value["requirement"]:
                        del self.quote_sources[source_id], self.packet["requirements"][source_id]
                    self.pending.append(source_id)
                    continue
            self.supplied.append(source_id)
            self.audit[name].update(supplied=True, reason=entry["coverage"])
            self.audit[name].setdefault("supplied_units", []).append(source_id)
        self.packet["coverage"]["repeated_comparison_sources"] = [
            source_id for source_id in self.comparison_context if source_id in self.supplied
        ]
        self.packet["coverage"]["comparison_context_limit_bytes"] = COMPARISON_BYTES
        self.packet["coverage"]["repeated_requested_json_units"] = [
            source_id for source_id in self.requested_recomparisons if source_id in self.supplied
        ]
        self.packet["coverage"]["requested_json_recomparison_limit_bytes"] = COMPARISON_BYTES
        self.packet["coverage"]["recomparison_needs_narrower_selection"] = self.recompare_omissions
        for source_id in self.pending:
            entry = self.by_id[source_id]["entry"]
            if len(self.packet["coverage"]["pending_material"]) < 24:
                self.packet["coverage"]["pending_material"].append(
                    {
                        "source": source_id,
                        "file": entry["file"],
                        "reason": "bounded_batch_capacity",
                        "domains": sorted(set(entry["domains"]).intersection(self.domains)),
                    }
                )
            self.audit[entry["file"]].setdefault("pending_units", []).append(source_id)

    def finish(self):
        """Record pending counts and the audit inventory; the final packet must still fit."""
        self.packet["coverage"]["pending_unit_count"] = len(self.pending)
        self.packet["coverage"]["pending_details_omitted"] = max(0, len(self.pending) - 24)
        self.packet["coverage"]["pending_domains"] = sorted(
            {
                domain
                for source_id in self.pending
                for domain in self.by_id[source_id]["entry"]["domains"]
                if domain in self.domains
            }
        )
        for item in self.audit.values():
            if "alias_of" in item:
                original = self.audit[item["alias_of"]]
                item.update(supplied=original["supplied"], supplied_units=original.get("supplied_units", []))
        self.packet["coverage"]["omitted_file_counts"] = dict(
            Counter(item["reason"] for item in self.audit.values() if not item["supplied"])
        )
        requested_units = {}
        for request in self.focus_sources:
            name, separator, fragment = request.partition("#")
            canonical = self.audit.get(name, {}).get("alias_of", name)
            resolved = canonical + (separator + fragment if separator else "")
            if request in self.exact_requests:
                requested_units[request] = self.exact_requests[request]
            elif resolved in self.by_id:
                requested_units[request] = [resolved]
            else:
                requested_units[request] = sorted(
                    {
                        item["id"]
                        for item in self.units
                        if item["entry"]["file"] == resolved
                        or item["id"].startswith(resolved + "/")
                        or item["id"].startswith(resolved + "@")
                    }
                )
        inventory = {
            "schema_version": 1,
            "domains": list(self.domains),
            "files": self.audit,
            "supplied_units": self.supplied,
            "pending_units": self.pending,
            "requested_units": requested_units,
            "original_prior_findings": self.prior_audit,
        }
        self.packet["limits"]["selected_image_source_bytes"] = self.total_image_bytes
        schema = self.schema_factory(self.quote_sources, self.available)
        size = transport_bytes(self.packet, schema, self.instructions)
        if size > MAX_TEXT_BYTES:
            raise ValueError("Task critic coverage metadata exceeds the bounded packet; no inference started")
        return CriticPacket(
            self.packet,
            schema,
            self.quote_sources,
            self.available,
            self.images,
            inventory,
            size,
            self.supplied,
            self.pending,
            requested_units,
        )
