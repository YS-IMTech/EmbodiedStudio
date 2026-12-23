"""Loopback Studio API. HTTP reads and browser connections never own workers."""

from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import mimetypes
from pathlib import Path
import re
from typing import Callable
from urllib.parse import parse_qs, quote, unquote, urlparse

from embodied_studio.evaluation.evaluation import ROOT, EvaluationConfig, default_results_root, service_endpoint
from embodied_studio.models.agents.registry import ACCOUNT_BACKEND, agent_executable
from embodied_studio.resources.runtime.deployment import HOST, STUDIO_PORT
from embodied_studio.studio.backend.evaluations import EvaluationService
from embodied_studio.studio.backend.project_deletion import DeletionError, ProjectDeletion
from embodied_studio.studio.backend.results import ResultService
from embodied_studio.studio.backend.state import MAX_TITLE_CHARS, JobStore, StateError
from embodied_studio.tasks.core import catalog_tasks, inspect_task, register_task

# Python's strict table lacks .webp, and hosts without /etc/mime.types would serve docs images as bytes.
mimetypes.add_type("image/webp", ".webp")


class StudioService:
    def __init__(self, directory, profiles):
        self.directory, self.root = Path(directory).resolve(), ROOT.resolve()
        # Writable launch directory, never the installed package resource tree.
        self.default_results_root = default_results_root()
        self.store = JobStore(self.directory / "studio.sqlite3")
        self.catalog = self.directory / "catalog.json"
        self.profiles = {}
        data = json.loads(Path(profiles).read_text())
        if set(data) - {"profiles", "authoring"} or not isinstance(data.get("profiles"), list):
            raise ValueError("Provide a profiles list")
        for entry in data["profiles"]:
            if set(entry) != {"id", "title", "config"} or not re.fullmatch(r"[a-z0-9_-]+", entry["id"]):
                raise ValueError("Invalid profile entry")
            if entry["id"] in self.profiles:
                raise ValueError("Duplicate profile")
            self.profiles[entry["id"]] = (entry["title"], EvaluationConfig.load(self.root / entry["config"]))
        from embodied_studio.studio.backend.tasks.authoring import AuthoringService

        self.authoring = AuthoringService(self, data["authoring"]) if data.get("authoring") is not None else None
        from embodied_studio.studio.backend.tasks.task_reviews import TaskReviewService

        self.task_reviews = TaskReviewService(self)
        self._connections = None
        from embodied_studio.studio.backend.environment import EnvironmentService

        self.environment = EnvironmentService(self)
        self.project_deletion = ProjectDeletion(self)
        from embodied_studio.studio.backend.tasks.task_lifecycle import TaskLifecycle

        self.lifecycle = TaskLifecycle(self)
        from embodied_studio.studio.backend.policy_services import PolicyServices

        self.policy_services = PolicyServices(self)
        self.evaluations = EvaluationService(self)
        self.results = ResultService(self)
        self.policy_services.refresh()

    def connection_action(self, operation, payload, profile=None, endpoint=None):
        if profile:
            if operation == "create" and isinstance(payload, dict) and "api_key" in payload:
                raise ValueError("Use a credential reference configured on the remote inference host")
            import uuid

            from embodied_studio.transport.client import ServiceClient

            if profile not in self.profiles:
                raise ValueError("Unknown policy profile")
            # Only the service address is needed; the profile may name no connection.
            settings = self.environment.evaluation_config(profile).resolved_policy_settings(require_connection=False)
            address = endpoint or settings.get("endpoint")
            service_endpoint(address)
            identity = uuid.uuid4().hex
            client = ServiceClient(url=address, client_id=identity, request_timeout_s=90, max_connect_attempts=1)
            try:
                return client.call("connection_action", {"operation": operation, "payload": payload})
            finally:
                client.close()
        if self._connections is None:
            from embodied_studio.models.connections import ConnectionManager

            # Connections run on the account runtime; the authoring executable is reused only when authoring runs on it.
            if self.authoring is None:
                executable = None
            elif self.authoring.config.backend == ACCOUNT_BACKEND:
                executable = self.authoring.config.executable
            else:
                executable = agent_executable(backend=ACCOUNT_BACKEND)
            self._connections = ConnectionManager(executable)
        return self._connections.call(operation, payload)

    def project_directory(self, identity):
        if identity not in {p["id"] for p in self.store.list_projects()}:
            raise StateError("Unknown project")
        if self.store.project_deletion(identity):
            raise StateError("Project deletion is incomplete. Retry deletion before using this project.")
        return self.directory / "projects" / identity

    def catalog_entries(self):
        """The local task catalog: each registered version with its path."""
        return catalog_tasks(self.catalog)

    def tasks(self):
        return [
            {"version": key, "task_name": value["task_name"]} for key, value in sorted(self.catalog_entries().items())
        ]

    def project_task(self, project, identity):
        if any(
            not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", v) or v in (".", "..")
            for v in identity.values()
        ):
            raise ValueError("Invalid task identity")
        return self.project_directory(project) / "tasks" / identity["id"] / identity["version"]

    def require_authoring(self):
        if self.authoring is None:
            raise ValueError("Scene authoring is not configured")
        return self.authoring

    def options(self):
        """Profiles, catalog versions, the names the GUI shows and the defaults and limits it applies."""
        from embodied_studio.models.client_settings import client_name
        from embodied_studio.models.providers.registry import FAMILY_NAMES, PROVIDER_LABELS
        from embodied_studio.models.providers.selection import COMPATIBLE_ENDPOINT_FAMILIES, REGION_PREFIXES
        from embodied_studio.models.service.catalog import STATUS_LABELS
        from embodied_studio.models.service.settings import DEFAULT_EVALUATION_IMAGE_THRESHOLD
        from embodied_studio.policies.planning.motion_backend import MODE_TITLES
        from embodied_studio.policies.selection import ROUTE_TITLES, STRATEGIES
        from embodied_studio.tasks.task_request import MAX_ARCHIVE_BYTES

        # A configured connection is the GUI's default until the user chooses another one in the browser.
        profiles = [
            {
                "id": key,
                "title": title,
                "environment": config.env_config,
                "vlm_route": config.vlm_route,
                "episodes": config.episodes,
                "service_endpoint": settings.get("endpoint"),
                "connection": settings.get("connection"),
            }
            for key, (title, _) in self.profiles.items()
            for config in [self.environment.evaluation_config(key)]
            for settings in [config.resolved_policy_settings(require_connection=False)]
        ]
        return {
            "profiles": profiles,
            "catalog": self.tasks(),
            "model_families": [
                {
                    "id": family,
                    "name": name,
                    "client": client_name(family),
                    "compatible_endpoint": family in COMPATIBLE_ENDPOINT_FAMILIES,
                }
                for family, name in FAMILY_NAMES.items()
            ],
            "providers": [{"id": provider, "label": label} for provider, label in PROVIDER_LABELS.items()],
            "routes": [{"id": strategy.route, "title": ROUTE_TITLES[strategy.route]} for strategy in STRATEGIES],
            "motion_backends": [{"id": mode, "title": title} for mode, title in MODE_TITLES.items()],
            "authoring": None
            if self.authoring is None
            else {"max_archive_bytes": MAX_ARCHIVE_BYTES, "connection": self.authoring.config.connection},
            "model_statuses": STATUS_LABELS,
            "region_prefixes": REGION_PREFIXES,
            "default_image_threshold": DEFAULT_EVALUATION_IMAGE_THRESHOLD,
            "max_title_chars": MAX_TITLE_CHARS,
        }

    @staticmethod
    def review_options():
        """Build defaults and the limits their owners enforce, so the GUI repeats no rule."""
        from embodied_studio.authoring.construction.appearance import appearance
        from embodied_studio.authoring.review import quality_budget
        from embodied_studio.authoring.workflow import WorkflowOptions

        return {
            "workflow_defaults": WorkflowOptions().document(),
            "defaults": quality_budget.QualityOptions().document(),
            "refinement_defaults": appearance.AppearanceOptions().document(),
            "physical_validation_modes": list(quality_budget.PHYSICAL_VALIDATION_MODES),
            "limits": {
                "quality": {
                    "checks": quality_budget.MAX_PHYSICAL_CHECKS,
                    "check_chars": quality_budget.MAX_CHECK_CHARS,
                    "min_repair_rounds": quality_budget.MIN_REPAIR_ROUNDS,
                    "min_seconds": quality_budget.MIN_SECONDS,
                    "min_validation_rounds": quality_budget.MIN_VALIDATION_ROUNDS,
                },
                "refinement": {
                    "rounds": [appearance.MIN_ROUNDS, appearance.MAX_ROUNDS],
                    "seconds": [appearance.MIN_SECONDS, appearance.MAX_SECONDS],
                    "focus": appearance.MAX_FOCUS,
                    "focus_chars": appearance.MAX_FOCUS_CHARS,
                },
            },
        }

    def artifacts(self, job_id):
        job = self.store.get_job(job_id)
        if job["kind"] == "authoring":
            if self.authoring is None:
                raise ValueError("Configure authoring to view scene outputs")
            return self.authoring.artifacts(job)
        return self.results.artifacts(job_id)

    def artifact_file(self, job_id, key):
        """The one job-owned file behind an artifact URL, which may carry several presentation labels."""
        items = self.artifacts(job_id)
        requested = f"/api/jobs/{job_id}/artifacts/{quote(key, safe='')}"
        matches = [item for item in items if item["url"] == requested]
        paths = {Path(item["path"]) for item in matches}
        # Distinct file paths sharing a URL remain ambiguous.
        if len(paths) != 1:
            raise ValueError("Unknown artifact")
        if any(item.get("available") is False for item in matches):
            raise FileNotFoundError("Artifact unavailable: " + matches[0]["unavailable_reason"])
        return paths.pop()

    @staticmethod
    def route(method, path):
        """The route serving ``method`` on ``path`` and its path arguments, or ``(None, None)``."""
        parts = _segments(path)
        for route in ROUTES:
            args = route.match(method, parts)
            if args is not None:
                return route, args
        return None, None

    def dispatch(self, method, path, body=None, query=None):
        # File-producing GETs (workspace initialization and bundles)
        # share the same gate as writes. Account/model requests remain independent.
        if _segments(path)[:2] == ["api", "projects"]:
            with self.store.project_access():
                return self._dispatch(method, path, body, query)
        return self._dispatch(method, path, body, query)

    def _dispatch(self, method, path, body, query):
        self.policy_services.refresh()
        route, args = self.route(method, path)
        # A streamed upload is read by the HTTP handler itself.
        if route is None or route.stream:
            raise ValueError("Unknown operation")
        return route.call(self, args, body, query or {})


@dataclass(frozen=True)
class Route:
    """One API operation: ``{name}`` in the path matches one segment and becomes an argument."""

    method: str
    path: str
    call: Callable
    max_body: int = 64 * 1024
    stream: bool = False

    def match(self, method, parts):
        pattern = self.path.split("/")
        if method != self.method or len(parts) != len(pattern):
            return None
        args = {}
        for name, part in zip(pattern, parts):
            if name.startswith("{"):
                args[name[1:-1]] = part
            elif name != part:
                return None
        return args


def _segments(path):
    return [unquote(part) for part in path.strip("/").split("/")]


def _query(query, key, default=None):
    return query.get(key, [default])[0]


def _fields(body, allowed, message, required=()):
    """``body`` when it is an object with only ``allowed`` keys and every ``required`` one."""
    if not isinstance(body, dict) or set(body) - set(allowed) or set(required) - set(body):
        raise ValueError(message)
    return body


def _project(studio, args):
    """The project of a project route, after checking it exists and has no unfinished deletion."""
    studio.project_directory(args["project"])
    return args["project"]


def _check_policy_service(studio, body):
    _fields(body, ("profile", "endpoint"), "Select a policy service to check", ("profile",))
    return studio.policy_services.check(body["profile"], body.get("endpoint"))


def _install_benchmarks(body):
    from embodied_studio.tasks.catalog.benchmarks import install_benchmarks

    _fields(
        body,
        ("source", "root", "tasks", "profile", "revision"),
        "Provide a benchmark source and optional task selection",
    )
    if body.get("source") is not None and not isinstance(body["source"], str):
        raise ValueError("Source must be a local directory, HTTPS collection or hf:// dataset")
    return install_benchmarks(**body)


def _benchmark_status(query):
    from embodied_studio.tasks.catalog.robocha40 import material_status

    return material_status(root=_query(query, "root"))


def _connection_action(studio, body):
    _fields(body, ("operation", "payload", "profile", "endpoint"), "Provide a connection action")
    return studio.connection_action(
        body.get("operation"), body.get("payload", {}), body.get("profile"), body.get("endpoint")
    )


def _saved_tasks(studio, project):
    directory = studio.project_directory(project) / "tasks"
    return [inspect_task(path.parent) for path in sorted(directory.glob("*/*/task.json"))]


def _register(studio, project, body):
    _fields(body, ("id", "version"), "Select a saved task id and version", ("id", "version"))
    return register_task(studio.project_task(project, body), studio.catalog)


def _task_bundle(studio, project, query):
    return studio.require_authoring().bundle(project, _query(query, "review", ""), _query(query, "profile", "full"))


def _model_catalog(studio, profile, query):
    keys = ("endpoint", "connection", "provider", "model", "effort", "image_threshold")
    return studio.evaluations.models(
        profile, *(_query(query, key) for key in keys), model_family=_query(query, "model_family")
    )


def _authoring_models(studio, query):
    keys = ("connection", "provider", "model", "effort")
    return studio.require_authoring().models(*(_query(query, key) for key in keys))


def _named_jobs(jobs):
    """Each job with its model's name where the model registry knows it, so Run history needs no catalogue."""
    from embodied_studio.models.providers.registry import known_model

    for job in jobs:
        config = (job.get("request") or {}).get("config") or {}
        agent = config.get("agent") or {}
        spec = (
            known_model(agent.get("model"), provider=agent.get("provider"))
            if job["kind"] == "authoring"
            else known_model(
                config.get("vlm_model"), provider=config.get("vlm_provider"), family=config.get("vlm_model_family")
            )
        )
        job["model_name"] = spec.display_name if spec else None
    return jobs


IMPORT_BODY = 3 * 1024 * 1024
ROUTES = (
    Route("GET", "api/policy-services", lambda s, a, b, q: s.policy_services.describe()),
    Route("POST", "api/policy-services", lambda s, a, b, q: s.policy_services.register(b)),
    Route("POST", "api/policy-services/check", lambda s, a, b, q: _check_policy_service(s, b)),
    Route("GET", "api/environment", lambda s, a, b, q: s.environment.describe()),
    Route("POST", "api/environment", lambda s, a, b, q: s.environment.save(b)),
    Route(
        "POST",
        "api/environment/check",
        lambda s, a, b, q: s.environment.check(
            _fields(b, ("settings",), "Provide optional environment settings to check").get("settings")
        ),
    ),
    Route(
        "GET",
        "api/connections",
        lambda s, a, b, q: s.connection_action("list", {}, _query(q, "profile"), _query(q, "endpoint")),
    ),
    Route("POST", "api/connections", lambda s, a, b, q: _connection_action(s, b)),
    Route("GET", "api/benchmarks", lambda s, a, b, q: _benchmark_status(q)),
    Route("POST", "api/benchmarks/install", lambda s, a, b, q: _install_benchmarks(b)),
    Route("GET", "api/options", lambda s, a, b, q: s.options()),
    Route("GET", "api/authoring/review-options", lambda s, a, b, q: s.review_options()),
    Route("GET", "api/authoring/models", lambda s, a, b, q: _authoring_models(s, q)),
    Route("GET", "api/profiles/{profile}/models", lambda s, a, b, q: _model_catalog(s, a["profile"], q)),
    # Projects. Deletion and its preview also serve a project whose deletion is unfinished.
    Route("GET", "api/projects", lambda s, a, b, q: s.store.list_projects()),
    Route(
        "POST",
        "api/projects",
        lambda s, a, b, q: s.store.create_project(
            _fields(b, ("title",), "Provide a project title", ("title",))["title"]
        ),
    ),
    Route("DELETE", "api/projects/{project}", lambda s, a, b, q: s.project_deletion.delete(a["project"], b)),
    Route("GET", "api/projects/{project}/deletion", lambda s, a, b, q: s.project_deletion.preview(a["project"])),
    Route(
        "GET",
        "api/projects/{project}/review-scene/{review}",
        lambda s, a, b, q: s.lifecycle.scene(a["project"], a["review"]),
    ),
    Route(
        "GET",
        "api/projects/{project}/review-scene/{review}/{name}",
        lambda s, a, b, q: s.lifecycle.scene(a["project"], a["review"], a["name"]),
    ),
    Route("GET", "api/projects/{project}/task-settings", lambda s, a, b, q: s.task_reviews.task_state(_project(s, a))),
    Route(
        "GET",
        "api/projects/{project}/task-review",
        lambda s, a, b, q: s.task_reviews.review(_project(s, a), _query(q, "review", "")),
    ),
    Route("GET", "api/projects/{project}/task-lifecycle", lambda s, a, b, q: s.lifecycle.state(_project(s, a))),
    Route("POST", "api/projects/{project}/begin-edit", lambda s, a, b, q: s.lifecycle.begin_edit(_project(s, a), b)),
    Route(
        "POST",
        "api/projects/{project}/policy-options",
        lambda s, a, b, q: s.evaluations.policy_options(_project(s, a), b),
    ),
    Route(
        "POST", "api/projects/{project}/authoring", lambda s, a, b, q: s.require_authoring().queue(_project(s, a), b)
    ),
    Route(
        "POST",
        "api/projects/{project}/task-requests",
        lambda s, a, b, q: s.require_authoring().queue_package(_project(s, a), b),
        # The HTTP limit of a base64 Task Input; the decoded ZIP has its own limit.
        max_body=90 * 1024 * 1024,
    ),
    Route(
        "POST",
        "api/projects/{project}/prepare-task",
        lambda s, a, b, q: s.require_authoring().prepare_task(_project(s, a), b),
    ),
    Route(
        "POST",
        "api/projects/{project}/confirm-task",
        lambda s, a, b, q: s.require_authoring().save_task(_project(s, a), b),
    ),
    Route(
        "POST",
        "api/projects/{project}/export-task",
        lambda s, a, b, q: s.require_authoring().export_task(_project(s, a), b),
    ),
    Route("GET", "api/projects/{project}/task-bundle", lambda s, a, b, q: _task_bundle(s, _project(s, a), q)),
    Route("GET", "api/projects/{project}/jobs", lambda s, a, b, q: _named_jobs(s.store.list_jobs(_project(s, a)))),
    Route("POST", "api/projects/{project}/evaluations", lambda s, a, b, q: s.evaluations.queue(_project(s, a), b)),
    Route(
        "POST",
        "api/projects/{project}/benchmark-evaluations",
        lambda s, a, b, q: s.evaluations.queue_benchmarks(_project(s, a), b),
    ),
    Route("GET", "api/projects/{project}/tasks", lambda s, a, b, q: _saved_tasks(s, a["project"])),
    Route("POST", "api/projects/{project}/register", lambda s, a, b, q: _register(s, _project(s, a), b)),
    Route(
        "POST",
        "api/projects/{project}/runtime-uploads",
        lambda s, a, b, q: s.evaluations.upload_runtime(a["project"], *b),
        stream=True,
    ),
    # Task bundle imports
    Route("POST", "api/bundle-imports", lambda s, a, b, q: s.lifecycle.start(b)),
    Route("GET", "api/bundle-imports/{upload}", lambda s, a, b, q: s.lifecycle.upload(a["upload"], b)),
    Route("POST", "api/bundle-imports/{upload}", lambda s, a, b, q: s.lifecycle.upload(a["upload"], b), IMPORT_BODY),
    Route("DELETE", "api/bundle-imports/{upload}", lambda s, a, b, q: s.lifecycle.cancel(a["upload"]), IMPORT_BODY),
    Route(
        "POST", "api/bundle-imports/{upload}/finish", lambda s, a, b, q: s.lifecycle.finish(a["upload"]), IMPORT_BODY
    ),
    # Jobs
    Route("GET", "api/jobs/{job}/result-summary", lambda s, a, b, q: s.results.summary(a["job"])),
    Route("POST", "api/jobs/{job}/export-results", lambda s, a, b, q: s.results.export(a["job"])),
    Route("GET", "api/jobs/{job}/result-bundle", lambda s, a, b, q: s.results.bundle(a["job"])),
    Route(
        "GET", "api/jobs/{job}/runtime-device", lambda s, a, b, q: {"device": s.environment.running_device(a["job"])}
    ),
    Route(
        "GET", "api/jobs/{job}/events", lambda s, a, b, q: s.store.events(a["job"], after=int(_query(q, "after", 0)))
    ),
    Route("POST", "api/jobs/{job}/cancel", lambda s, a, b, q: s.store.request_cancel(a["job"])),
    Route("POST", "api/jobs/{job}/rerun", lambda s, a, b, q: s.evaluations.rerun(a["job"])),
    Route(
        "GET",
        "api/jobs/{job}/artifacts",
        lambda s, a, b, q: [{k: v for k, v in item.items() if k != "path"} for item in s.artifacts(a["job"])],
    ),
    Route("GET", "api/jobs/{job}/artifacts/{key}", lambda s, a, b, q: s.artifact_file(a["job"], a["key"])),
    Route("GET", "api/jobs/{job}/live", lambda s, a, b, q: s.results.live(a["job"])),
    Route(
        "GET",
        "api/jobs/{job}/live/{index}/{snapshot}/{camera}",
        lambda s, a, b, q: s.results.live_image(a["job"], int(a["index"]), a["snapshot"], a["camera"]),
    ),
    Route("GET", "api/jobs/{job}/scene3d", lambda s, a, b, q: s.results.scene_view(a["job"])),
    Route(
        "GET",
        "api/jobs/{job}/scene3d/{source}/{name}",
        lambda s, a, b, q: s.results.scene_view(a["job"], a["source"], a["name"]),
    ),
    Route("GET", "api/jobs/{job}/result-files/{file}", lambda s, a, b, q: s.results.result_file(a["job"], a["file"])),
)


def make_server(service, port=STUDIO_PORT):
    frontend = (Path(__file__).resolve().parents[1] / "frontend").resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, status, data):
            payload = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _file(self, path):
            size = path.stat().st_size
            start, end, status = 0, size - 1, 200
            value = self.headers.get("Range")
            if value:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", value)
                if not match:
                    return self._json(416, {"error": "Unsupported byte range"})
                start = int(match[1])
                end = min(int(match[2]) if match[2] else end, end)
                if not 0 <= start <= end < size:
                    return self._json(416, {"error": "Invalid byte range"})
                status = 206
            self.send_response(status)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    chunk = stream.read(min(remaining, 65536))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def _reject_foreign(self, method):
            """Answer 403 unless the request came through loopback, and for writes from this origin."""
            host = self.headers.get("Host", "")
            if host.split(":")[0] not in ("localhost", HOST):
                self._json(403, {"error": "Use the loopback address or an SSH tunnel"})
                return True
            origin = self.headers.get("Origin")
            if method in ("POST", "DELETE") and (
                (origin and origin != "http://" + host) or self.headers.get("Sec-Fetch-Site") == "cross-site"
            ):
                self._json(403, {"error": "Cross-origin writes are disabled"})
                return True
            return False

        def _body(self, route):
            length = int(self.headers.get("Content-Length", "0"))
            limit = Route.max_body if route is None else route.max_body
            if length <= 0 or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise ValueError("Send a JSON request body")
            if length > limit:
                raise ValueError("JSON request exceeds this endpoint's size limit")
            return json.loads(self.rfile.read(length))

        def _frontend_file(self, path):
            """Serve a frontend file; False when ``path`` names none."""
            if path not in ("/", "/index.html", "/app.js") and not path.startswith(
                ("/core/", "/features/", "/styles/", "/assets/", "/vendor/")
            ):
                return False
            target = (frontend / unquote("index.html" if path == "/" else path[1:])).resolve()
            if not target.is_relative_to(frontend) or not target.is_file():
                self._json(404, {"error": "Frontend asset not found"})
            else:
                self._file(target)
            return True

        def _docs_file(self, path):
            """Serve the bundled documentation; False when ``path`` is outside /docs."""
            if path == "/docs":
                self.send_response(301)
                self.send_header("Location", "/docs/")
                self.end_headers()
                return True
            if not path.startswith("/docs/"):
                return False
            docs = (service.root / "docs").resolve()
            target = (docs / (unquote(path.removeprefix("/docs").lstrip("/")) or "index.html")).resolve()
            if not target.is_relative_to(docs) or not target.is_file():
                self._json(404, {"error": "Documentation file not found"})
            else:
                self._file(target)
            return True

        def _handle(self, method):
            try:
                if self._reject_foreign(method):
                    return
                parsed = urlparse(self.path)
                query = parse_qs(parsed.query)
                body = None
                if method in ("POST", "DELETE"):
                    route, args = StudioService.route(method, parsed.path)
                    if route is not None and route.stream:
                        if self.headers.get_content_type() != "application/zip":
                            raise ValueError("Expected a Runtime ZIP upload")
                        length = int(self.headers.get("Content-Length", "0"))
                        return self._json(200, route.call(service, args, (self.rfile, length), query))
                    body = self._body(route)
                elif self._frontend_file(parsed.path) or self._docs_file(parsed.path):
                    return
                result = service.dispatch(method, parsed.path, body, query)
                if isinstance(result, Path):
                    self._file(result)
                else:
                    self._json(200, result)
            except DeletionError as error:
                self._json(409, {"error": str(error), "code": error.code})
            except (ValueError, StateError, KeyError, TypeError, FileNotFoundError) as error:
                self._json(400, {"error": str(error)})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:
                logging.getLogger(__name__).exception("Unhandled Studio API operation")
                self._json(500, {"error": "Studio operation failed; inspect server-side evidence"})

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

        def do_DELETE(self):
            self._handle("DELETE")

    return ThreadingHTTPServer((HOST, port), Handler)
