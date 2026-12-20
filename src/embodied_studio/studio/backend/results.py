"""Evaluation outputs: result directories, reports, exports, recordings, live previews and 3D scene views."""

from __future__ import annotations

import json
from pathlib import Path
import re
import threading
import time
from urllib.parse import quote

from embodied_studio.studio.backend.artifacts import artifact_url
from embodied_studio.studio.workers.evaluation import RESULT_DIRECTORIES


class ResultService:
    """Read what evaluation runs recorded; never start, stop or change a run."""

    def __init__(self, studio):
        self.studio = studio
        self._cache = {}
        self._lock = threading.RLock()

    def result_directories(self, job_id):
        studio = self.studio
        job = studio.store.get_job(job_id)
        if job["kind"] != "evaluation":
            return []
        # Read the recorded destinations without revalidating task or model sources.
        config = job["request"]["config"]
        root = Path(config["results_root"]).resolve()
        paths = []
        for event in studio.store.events(job_id):
            if event["kind"] == "progress.evaluation_started":
                paths = event["details"]["results"]
        receipt = studio.directory / "jobs" / job_id / RESULT_DIRECTORIES
        if not paths and receipt.is_file():
            paths = json.loads(receipt.read_text())
        directories = []
        for index, result in enumerate(paths):
            directory = Path(result).parent.resolve()
            if not directory.is_relative_to(root) or directory.name != job_id:
                raise ValueError("Invalid job result directory")
            tasks = config["tasks"]
            task = tasks[index] if index < len(tasks) else directory.relative_to(root).parts[1]
            directories.append((task, directory))
        return directories

    def report(self, job_id, *, fresh=False):
        from embodied_studio.evaluation.records.evaluation_results import (
            TERMINAL,
            build_report,
            public_report,
        )
        from embodied_studio.json_files import write_json

        studio = self.studio
        job = studio.store.get_job(job_id)
        if job["kind"] != "evaluation":
            raise ValueError("Select an evaluation run")
        studio.project_directory(job["project_id"])
        with self._lock:
            cached = self._cache.get(job_id)
            key = (job["state"], job["updated_at"])
            if not fresh and cached and cached[0] == key and time.monotonic() - cached[1] < 30:
                return cached[2]
            events = studio.store.events(job_id)
            job["started_at"] = next((e["created_at"] for e in events if e["kind"] == "claimed"), None)
            job["finished_at"] = job["updated_at"] if job["state"] in TERMINAL else None
            directories = self.result_directories(job_id)
            report = build_report(job, directories)
            roots = [directory.resolve() for _, directory in directories]
            files = {item["name"]: item for item in report["_files"]}
            for ep in report["episodes"]:
                for camera in ep["recordings"]:
                    item = files[camera["file"]]
                    identity = artifact_url(job_id, Path(item["path"]), roots).rsplit("/", 1)[-1]
                    item["url"] = f"/api/jobs/{job_id}/result-files/{identity}"
                    camera["url"] = item["url"]
                    camera["name"] = Path(item["path"]).name
                    camera["episode"] = ep["id"]
            if job["state"] in TERMINAL:
                write_json(
                    studio.directory / "jobs" / job_id / "result-summary.json",
                    public_report(report),
                    ensure_ascii=False,
                )
            # Bound cache size; archived files remain the source of truth across server restarts.
            if len(self._cache) >= 32:
                self._cache.pop(next(iter(self._cache)))
            self._cache[job_id] = (key, time.monotonic(), report)
            return report

    def summary(self, job_id):
        from embodied_studio.evaluation.records.evaluation_results import public_report

        return public_report(self.report(job_id))

    def export(self, job_id):
        from embodied_studio.evaluation.records.result_bundle import export_result_bundle

        with self._lock:
            report = self.report(job_id, fresh=True)
            destination = self.studio.directory / "jobs" / job_id / f"evaluation-{job_id}.zip"
            export_result_bundle(report, destination)
            return {
                "url": f"/api/jobs/{job_id}/result-bundle",
                "bytes": destination.stat().st_size,
                "name": destination.name,
            }

    def bundle(self, job_id):
        from embodied_studio.evaluation.records.evaluation_results import safe_file

        job = self.studio.store.get_job(job_id)
        self.studio.project_directory(job["project_id"])
        return safe_file(self.studio.directory / "jobs" / job_id, f"evaluation-{job_id}.zip")

    def result_file(self, job_id, identity):
        """A recording the job's report lists, by the identity in its URL."""
        requested = f"/api/jobs/{job_id}/result-files/{quote(identity, safe='')}"
        for item in self.report(job_id)["_files"]:
            if item.get("url") == requested:
                from embodied_studio.evaluation.records.evaluation_results import safe_file

                for _, root in self.result_directories(job_id):
                    path = Path(item["path"])
                    if path.is_relative_to(root):
                        return safe_file(root, path.relative_to(root))
        raise ValueError("Unknown result recording")

    def live(self, job_id):
        from embodied_studio.policies.observations.observations import read_preview

        previews = []
        for index, (task, directory) in enumerate(self.result_directories(job_id)):
            record = read_preview(directory)
            if record is None:
                continue
            previews.append(
                {
                    **record,
                    "task": task,
                    "images": [
                        {"camera": camera, "url": f"/api/jobs/{job_id}/live/{index}/{record['snapshot']}/{camera}"}
                        for camera in record["cameras"]
                    ],
                }
            )
        return previews

    def live_image(self, job_id, index, snapshot, camera):
        from embodied_studio.policies.observations.observations import CAMERA

        directories = self.result_directories(job_id)
        if (
            not 0 <= index < len(directories)
            or not re.fullmatch(r"[a-f0-9]{32}", snapshot)
            or not CAMERA.fullmatch(camera)
        ):
            raise ValueError("Unknown observation image")
        directory = directories[index][1]
        path = directory / "_live" / snapshot / (camera + ".jpg")
        if not path.resolve().is_relative_to(directory) or path.is_symlink() or not path.is_file():
            raise ValueError("Observation image has expired or is unavailable")
        return path

    def artifacts(self, job_id):
        """The result file and the recordings of each of the run's result directories."""
        artifacts = []
        directories = self.result_directories(job_id)
        roots = [directory.resolve() for _, directory in directories]
        for task, directory in directories:
            directory = directory.resolve()
            declared = []
            camera_metadata = {}
            result = directory / "_result.json"
            if result.is_file() and not result.is_symlink():
                from embodied_studio.evaluation.records.evaluation_records import validate_episode_records

                for episode, detail in json.loads(result.read_text()).get("details", {}).items():
                    declared.extend(validate_episode_records(directory, detail))
                    for record in detail.get("recordings", []):
                        camera_metadata[str(directory / record["file"])] = {
                            "camera": record["camera"],
                            "episode": episode,
                        }
            for path in sorted(directory.iterdir()) if directory.exists() else []:
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and (
                        path.name == "_result.json"
                        or re.fullmatch(r"episode_[0-9]+_cam_[a-z_]+_(success|fail)\.mp4", path.name)
                    )
                ):
                    artifacts.append(
                        {
                            "task": task,
                            "name": path.name,
                            "path": str(path),
                            "url": artifact_url(job_id, path, roots),
                            **camera_metadata.get(str(path), {}),
                        }
                    )
            existing = {item["path"] for item in artifacts}
            for path in declared:
                if str(path) not in existing:
                    artifacts.append(
                        {
                            "task": task,
                            "name": str(path.relative_to(directory)),
                            "path": str(path),
                            "url": artifact_url(job_id, path, roots),
                            **camera_metadata.get(str(path), {}),
                        }
                    )
                    existing.add(str(path))
        return artifacts

    def scene_view_sources(self, job_id):
        job = self.studio.store.get_job(job_id)
        if job["kind"] == "evaluation":
            return [
                (f"live-{i}", directory / "_scene3d")
                for i, (_, directory) in enumerate(self.result_directories(job_id))
                if (directory / "_scene3d/scene.json").is_file()
            ]
        items = [item for item in self.studio.artifacts(job_id) if item["kind"] == "scene_3d"]
        # A loaded final task supersedes earlier construction layout previews.
        items.sort(key=lambda item: item["name"].startswith("Task "))
        return [(item["id"], Path(item["path"]).parent) for item in items]

    def scene_view(self, job_id, source=None, filename=None):
        from embodied_studio.simulation.scene_view import SNAPSHOT_FILES

        sources = self.scene_view_sources(job_id)
        if source is None:
            return [{"id": key, "url": f"/api/jobs/{job_id}/scene3d/{key}/"} for key, _ in sources]
        matches = [directory for key, directory in sources if key == source]
        if len(matches) != 1:
            raise ValueError("Unknown 3D scene")
        directory = matches[0]
        if not SNAPSHOT_FILES.fullmatch(filename or ""):
            raise ValueError("Invalid 3D asset")
        path = directory / filename
        if directory.is_symlink() or path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Invalid 3D asset path")
        if not path.is_file():
            raise FileNotFoundError("3D snapshot expired; refresh the view")
        return path
