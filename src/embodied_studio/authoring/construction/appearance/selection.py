"""Select actual construction evidence when independent review is disabled."""

import json

from embodied_studio.authoring.construction.appearance.critic import latest_critic_bundle
from embodied_studio.authoring.construction.build_readiness import verify_delivery
from embodied_studio.json_files import json_text, write_json
from embodied_studio.tasks.core import file_hash


def construction_bundle(workspace, candidate_id):
    # A host-recorded author request, never the absence of a critic receipt,
    # authorizes the optional route. Workspaces without that request remain critic-required.
    results = sorted(
        ((path, json.loads(path.read_text())) for path in (workspace.root / "evidence").glob("author-*-result.json")),
        key=lambda record: (record[1]["started_at"], record[0].name),
        reverse=True,
    )
    for path, result in results:
        completion = result.get("completion") or {}
        delivery = completion.get("delivery") or {}
        if delivery.get("candidate_id") != candidate_id or not completion.get("plan"):
            continue
        original = path.with_name(path.name.replace("-result.json", "-request.json"))
        request = json.loads(original.read_text())
        if request["workflow"]["appearance_critic"]:
            return latest_critic_bundle(workspace, candidate_id)
        if completion.get("critic_required") is not False:
            raise ValueError("Disabled review does not match the retained construction contract")
        verify_delivery(workspace, completion["plan"], delivery)
        target = workspace.root / "evidence" / ("construction-unreviewed-" + result["id"])
        target.mkdir(exist_ok=True)
        value = {
            "candidate_id": candidate_id,
            "original_request": request["prompt"],
            "construction_plan": completion["plan"],
            "construction_delivery": delivery,
            "review_status": "not_requested",
            "reference_images": request["images"],
        }
        destination = target / "request.json"
        if not destination.exists():
            write_json(destination, value)
        elif destination.read_bytes() != json_text(value).encode():
            raise ValueError("Unreviewed construction evidence changed")
        return {
            "files": {"request.json": destination},
            "sha256": {"request.json": file_hash(destination)},
            "receipt": {
                "id": result["id"],
                "candidate_id": candidate_id,
                "status": "not_requested",
                "receipt_sha256": file_hash(destination),
                "scope": "Native construction evidence only; independent appearance review disabled",
            },
        }
    return latest_critic_bundle(workspace, candidate_id)
