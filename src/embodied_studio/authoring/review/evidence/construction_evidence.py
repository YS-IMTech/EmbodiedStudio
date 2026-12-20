"""Retain every checked construction observation in an immutable task review."""

import json
from pathlib import Path
import shutil

from embodied_studio.authoring.construction.appearance.critic import verify_critic_receipt
from embodied_studio.authoring.construction.build_readiness import verify_delivery
from embodied_studio.authoring.tools.native import inspect_native
from embodied_studio.json_files import write_json
from embodied_studio.tasks.core import file_hash, inventory, safe_path


def archive_construction_evidence(workspace, appearance, destination: Path) -> dict:
    """Copy bound native inputs/outputs, not just the Task Setting's selected probe.

    The Critic bundle already validates the delivery. Recompute before and after
    copying so the archive cannot silently combine changing observations.
    """
    request_file = appearance["files"]["request.json"]
    if file_hash(request_file) != appearance["sha256"]["request.json"]:
        raise ValueError("Construction review request changed before evidence retention")
    request = json.loads(request_file.read_text())
    plan = request["construction_plan"]
    delivery = request["construction_delivery"]
    checked = verify_delivery(workspace, plan, delivery)
    if appearance["receipt"].get("status") != "not_requested":
        verify_critic_receipt(workspace, appearance["receipt"], plan, checked)
    else:
        from embodied_studio.authoring.construction.appearance.selection import construction_bundle

        if construction_bundle(workspace, checked["candidate_id"])["receipt"] != appearance["receipt"]:
            raise ValueError("Unreviewed construction must match the explicit host configuration")
    candidate_id = checked["candidate_id"]
    if candidate_id != appearance["receipt"]["candidate_id"]:
        raise ValueError("Construction archive and appearance review select different scenes")
    operation_ids = {
        candidate_id,
        delivery["reload_evidence"]["operation_id"],
        *delivery["physical_evidence"].values(),
        *(view["operation_id"] for view in delivery["appearance_review"].values() if "operation_id" in view),
    }
    reset = {"status": "not_run_for_candidate"}
    reset_receipt = None
    resets = [
        (path, value)
        for path in (workspace.root / "evidence").glob("native-*.json")
        if (value := json.loads(path.read_text())).get("operation") == "probe-reset"
        and value.get("arguments", {}).get("candidate_id") == candidate_id
    ]
    if resets:
        # Retain the latest reset outcome, by the start time each receipt records,
        # rather than hiding a failure behind an earlier pass. A failed reset remains
        # a failed record, not an accepted check, and wins a tie of start times.
        reset_receipt, value = max(
            resets, key=lambda item: (item[1]["started_at"], item[1].get("status") == "failed", item[0].name)
        )
        reset = {"id": value["id"], "status": value["status"]}
        if value["status"] == "reset_checked":
            operation_ids.add(value["id"])
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    if reset_receipt is not None:
        reset_hash = file_hash(reset_receipt)
        reset["receipt"] = "reset-receipt.json"
        shutil.copyfile(reset_receipt, destination / reset["receipt"])
        if file_hash(destination / reset["receipt"]) != reset_hash:
            raise ValueError("Reset outcome changed while copying")
    records, receipt_hashes = {}, {}
    pending = list(sorted(operation_ids))
    while pending:
        operation_id = pending.pop(0)
        if operation_id in records:
            continue
        receipt_path = workspace.root / "evidence" / f"native-{operation_id}.json"
        receipt = inspect_native(workspace, operation_id)
        original = workspace.root / "scratch/native" / operation_id
        if safe_path(workspace.root, receipt["directory"]) != original:
            raise ValueError("Native construction evidence directory differs from its identity")
        target = destination / "native" / operation_id
        target.mkdir(parents=True)
        receipt_hash = file_hash(receipt_path)
        shutil.copyfile(receipt_path, target / "receipt.json")
        shutil.copyfile(original / "worker.py", target / "worker.py")
        for field, folder in (("inputs", "input"), ("artifacts", "output")):
            if (original / folder).is_dir():
                shutil.copytree(original / folder, target / folder)
            if inventory(target / folder) != receipt[field]:
                raise ValueError("Native construction evidence changed while copying")
        if file_hash(target / "receipt.json") != receipt_hash:
            raise ValueError("Native construction receipt changed while copying")
        receipt_hashes[operation_id] = receipt_hash
        records[operation_id] = {
            "operation": receipt["operation"],
            "status": receipt["status"],
            "directory": f"native/{operation_id}",
        }
        if fixture := receipt.get("diagnostic_fixture"):
            pending.append(fixture["candidate_id"])
    if verify_delivery(workspace, plan, delivery) != checked:
        raise ValueError("Construction delivery changed while retaining its evidence")
    if file_hash(request_file) != appearance["sha256"]["request.json"]:
        raise ValueError("Construction review request changed while retaining its evidence")
    for operation_id, receipt_hash in receipt_hashes.items():
        if file_hash(workspace.root / "evidence" / f"native-{operation_id}.json") != receipt_hash:
            raise ValueError("Construction evidence receipt changed while copying")
    if reset_receipt is not None and file_hash(reset_receipt) != reset_hash:
        raise ValueError("Reset outcome changed while retaining construction evidence")
    result = {
        "schema_version": 1,
        "candidate_id": candidate_id,
        "scope": "Retained author-proposed criteria and native observations; no robot operation or task acceptance",
        "construction_plan": plan,
        "construction_delivery": delivery,
        "verification": checked,
        "native_operations": records,
        "reset": reset,
        "task_acceptance": False,
    }
    write_json(destination / "index.json", result)
    return {"index": "evidence/construction/index.json", "native_operation_count": len(records), "reset": reset}
