"""Studio commands: the web service and job worker, projects and jobs, the environment, policy services and tasks."""

import argparse
import asyncio
from contextlib import redirect_stdout
import json
from pathlib import Path
import signal
import sys

from embodied_studio.authoring.construction.appearance.appearance import MAX_ROUNDS, MIN_ROUNDS, AppearanceOptions
from embodied_studio.cli.arguments import (
    IMAGE_THRESHOLD_HELP,
    PROFILES_HELP,
    STATE_DIRECTORY,
    STATE_HELP,
    add_give_up_option,
    add_image_threshold_option,
    add_quality_arguments,
    add_vlm_options,
    chosen_compaction,
    quality_body,
)
from embodied_studio.resources.runtime.deployment import HOST, STUDIO_PORT
from embodied_studio.studio.backend.state import JobStore
from embodied_studio.studio.workers.evaluation import EvaluationJob
from embodied_studio.studio.workers.supervisor import JobSupervisor


async def run_worker(store, directory, once=False, profiles=None):
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for name in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(name, stop.set)
    handlers = {"evaluation": EvaluationJob(directory)}
    if profiles is not None:
        from embodied_studio.studio.backend.api import StudioService
        from embodied_studio.studio.workers.authoring import AuthoringJob

        if StudioService(directory, profiles).authoring is not None:
            handlers["authoring"] = AuthoringJob(directory)
    worker = JobSupervisor(
        store,
        handlers,
        worker_id="studio",
        lease_seconds=30,
        poll_seconds=0.25,
        cancel_grace_seconds=300,
    )
    try:
        await worker.run(stop, once=once)
    finally:
        for name in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(name)


def _store(args):
    return JobStore(args.state / "studio.sqlite3")


def _service(args):
    from embodied_studio.studio.backend.api import StudioService

    return StudioService(args.state, args.profiles)


def _authoring(args):
    authoring = _service(args).authoring
    if authoring is None:
        raise ValueError("Configure authoring before using the task workflow")
    return authoring


def start_web(args):
    from embodied_studio.studio.backend.api import make_server

    server = make_server(_service(args), args.port)
    print(f"Studio: http://{HOST}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def start_worker(args):
    asyncio.run(run_worker(_store(args), args.state, args.once, args.profiles))


def create_project(args):
    if args.full_zip is None:
        return _store(args).create_project(args.title)
    return _service(args).lifecycle.import_file(args.full_zip, args.title)


def list_projects(args):
    return _store(args).list_projects()


def list_jobs(args):
    return _store(args).list_jobs(args.project)


def show_job(args):
    return _store(args).get_job(args.job)


def list_events(args):
    return _store(args).events(args.job)


def cancel_job(args):
    return _store(args).request_cancel(args.job)


def edit_task(args):
    service = _service(args)
    current = service.lifecycle.state(args.project).get("active_draft")
    expected = None if args.expected_draft == "null" else args.expected_draft
    actual = current.get("id") if isinstance(current, dict) else current
    if actual != expected:
        raise ValueError("The draft changed; read task state before editing")
    return service.lifecycle.begin_edit(
        args.project,
        {"id": args.task_id, "version": args.version, "expected_draft": current},
    )


def match_policies(args):
    selection = (
        {"task_package": str(args.package.resolve())}
        if args.package
        else {"task_version": args.catalog_version}
        if args.catalog_version
        else {"project_task": {"id": args.task_id, "version": args.version}}
    )
    return _service(args).evaluations.policy_options(args.project, selection)


def policy_services(args):
    services = _service(args).policy_services
    with redirect_stdout(sys.stderr):
        return (
            services.register(json.loads(args.register.read_text()))
            if args.register
            else services.check(args.check)
            if args.check
            else services.describe()
        )


def show_environment(args):
    return _service(args).environment.describe()


def _environment_config(args):
    """The --config JSON: an environment as environment show prints it, with its revision and settings."""
    if args.config is None:
        return None
    config = json.loads(args.config.read_text())
    if not isinstance(config, dict) or not {"revision", "settings"} <= config.keys():
        raise ValueError("--config takes the environment as `environment show` prints it, with revision and settings")
    return config


def check_environment(args):
    environment = _service(args).environment
    config = _environment_config(args)
    with redirect_stdout(sys.stderr):
        return environment.check(config["settings"] if config is not None else None)


def save_environment(args):
    environment = _service(args).environment
    config = _environment_config(args)
    return environment.save({"revision": config["revision"], "settings": config["settings"]})


def list_artifacts(args):
    return _service(args).artifacts(args.job)


def queue_evaluation(args):
    service = _service(args)
    body = {"profile": args.profile}
    chosen = (
        "vlm_connection",
        "vlm_provider",
        "vlm_model",
        "vlm_model_family",
        "vlm_effort",
        "vlm_planning_mode",
    )
    body.update({k: getattr(args, k) for k in chosen if getattr(args, k) is not None})
    compaction = chosen_compaction(args.compact_images)
    if compaction:
        body["vlm_compaction"] = compaction
    if args.vlm_allow_give_up is not None:
        body["vlm_allow_give_up"] = args.vlm_allow_give_up
    if args.results_root:
        body["results_root"] = str(args.results_root.absolute())
    if args.package:
        body["task_package"] = str(args.package.resolve())
        if args.assets_root:
            body["assets_root"] = str(args.assets_root.resolve())
    else:
        body["project_task"] = {"id": args.task_id, "version": args.version}
    # Transport connection/status messages must not corrupt CLI JSON.
    with redirect_stdout(sys.stderr):
        return service.evaluations.queue(args.project, body)


def show_task_state(args):
    return _service(args).task_reviews.task_state(args.project)


def show_review(args):
    return _service(args).task_reviews.review(args.project, args.review)


def _build_body(args):
    body = quality_body(args)
    # The same selection as the Authoring Agent panel; omitted values use the deployment's.
    body.update(
        {
            key: getattr(args, key)
            for key in ("connection", "provider", "model", "effort")
            if getattr(args, key) is not None
        }
    )
    return body


def queue_build(args):
    authoring = _authoring(args)
    body = _build_body(args)
    if args.appearance_rounds is not None or args.allow_early_finish is not None:
        options = AppearanceOptions.parse(None).document()
        if args.appearance_rounds is not None:
            options["rounds"] = args.appearance_rounds
        if args.allow_early_finish is not None:
            options["allow_early_finish"] = args.allow_early_finish
        body["appearance_refinement"] = options
    with redirect_stdout(sys.stderr):
        return authoring.queue_package(args.project, {**body, "source": str(args.source.resolve())})


def continue_build(args):
    authoring = _authoring(args)
    body = _build_body(args)
    with redirect_stdout(sys.stderr):
        body["prompt"] = args.prompt_file.read_text()
        if args.resume:
            body["resume"] = args.resume
        # A draft from task edit starts a new run on that draft, as Studio's change box does.
        if args.edit_scene or not args.resume:
            body["task_selection"] = None
        return authoring.queue(args.project, body)


def save_task(args):
    return _authoring(args).save_task(
        args.project,
        {
            "review_id": args.review,
            "digest": args.digest,
            "confirm_rules": args.confirm_rules,
        },
    )


def export_task(args):
    authoring = _authoring(args)
    result = authoring.export_task(
        args.project,
        {
            "review_id": args.review,
            **({"assets_root": str(args.assets_root.resolve())} if args.assets_root else {}),
        },
    )
    result["path"] = str(authoring.task_bundle(args.project, args.review))
    return result


def main(argv=None, *, command_progs=None):
    parser = argparse.ArgumentParser(prog="embodied-studio studio", description=__doc__)
    parser.add_argument("--state", type=Path, default=Path(STATE_DIRECTORY), help=STATE_HELP)
    commands = parser.add_subparsers(dest="command", required=True)

    def add_command(name, summary):
        return commands.add_parser(name, help=summary, description=summary)

    project = add_command("project", "Create a Studio project, or import a Full ZIP into a new one")
    project.add_argument("title", help="Project title shown in Studio")
    project.add_argument(
        "--import",
        dest="full_zip",
        type=Path,
        metavar="FULL_ZIP",
        help="Full ZIP to open as the project's editable draft, as Import Full ZIP does in Studio",
    )
    project.add_argument("--profiles", type=Path, help=PROFILES_HELP + "; required with --import")
    add_command("projects", "List Studio projects")
    jobs = add_command("jobs", "List a project's retained jobs")
    jobs.add_argument("project", help="Studio project ID")
    for name, summary in (
        ("status", "Show a job's state and result"),
        ("cancel", "Cancel a queued job or request a running job to stop"),
        ("events", "List a job's progress events"),
    ):
        command = add_command(name, summary)
        command.add_argument("job", help="Job ID")
    worker = add_command("worker", "Run the serial worker that executes queued Studio jobs")
    worker.add_argument("--once", action="store_true", help="Run at most one queued job, then exit")
    worker.add_argument("--profiles", type=Path, help="Deployment profile (profiles.json); also run its authoring jobs")
    web = add_command("web", "Open the loopback Studio service; run worker separately")
    web.add_argument("--profiles", type=Path, required=True, help=PROFILES_HELP)
    web.add_argument("--port", type=int, default=STUDIO_PORT, help=f"Web port on {HOST} (default: {STUDIO_PORT})")
    for name, summary in (
        ("environment-show", "Show the environment defaults, host setup and last check"),
        ("environment-check", "Check this host's environment without saving or calling a model"),
        ("environment-save", "Save environment defaults from --config for future jobs"),
    ):
        command = add_command(name, summary)
        command.add_argument("--profiles", type=Path, required=True, help=PROFILES_HELP)
        if name != "environment-show":
            command.add_argument(
                "--config",
                type=Path,
                required=name == "environment-save",
                help="Environment JSON as environment show prints it; edit its settings",
            )
    policies = add_command("policy-options", "Match a saved task to platform policies and configured services")
    policies.add_argument("--profiles", type=Path, required=True, help=PROFILES_HELP)
    policies.add_argument("--project", required=True, help="Studio project ID")
    selection = policies.add_mutually_exclusive_group(required=True)
    selection.add_argument("--package", type=Path, help="Saved task package directory or archive")
    selection.add_argument("--task-id", help="Task saved in this project; requires --version")
    selection.add_argument("--catalog-version", help="Task in the Studio catalog, as id@version")
    policies.add_argument("--version", help="Saved task version; required with --task-id")
    services = add_command("policy-services", "List, register or check the same policy services as Studio")
    services.add_argument("--profiles", type=Path, required=True, help=PROFILES_HELP)
    action = services.add_mutually_exclusive_group()
    action.add_argument("--register", type=Path, help="JSON with revision, strategy and endpoint")
    action.add_argument("--check", metavar="PROFILE", help="Check the policy service of this profile ID")
    for name in ("task-state", "review", "author", "continue", "save", "export", "evaluate"):
        command = add_command(
            name,
            {
                "task-state": "Inspect generated candidates and pending reviews",
                "review": "Read the exact rules, sources and checks before saving",
                "author": "Queue a build of a task specification with the authoring agent",
                "continue": "Continue a retained authoring conversation with your answer or edit",
                "save": "Confirm the displayed review and save its fixed task privately",
                "export": "Export the confirmed task with editable sources and pinned resources",
                "evaluate": "Queue an evaluation of a saved task with a policy profile",
            }[name],
        )
        command.add_argument("--project", required=True, help="Studio project ID")
        command.add_argument("--profiles", required=True, type=Path, help=PROFILES_HELP)
        if name in ("review", "save", "export"):
            command.add_argument("--review", required=True, help="Review ID from task state")
        if name == "save":
            command.add_argument("--digest", required=True, help="Review digest shown by task review")
            command.add_argument(
                "--confirm-rules",
                action="store_true",
                required=True,
                help="Confirm the displayed rules and task content",
            )
        if name == "export":
            command.add_argument(
                "--assets-root", type=Path, help="Pinned resources; defaults to the common profile asset directory"
            )
        if name in ("author", "continue"):
            add_quality_arguments(command)
            for key, text in (
                (
                    "connection",
                    "Connection that runs the authoring agent and the critics "
                    "(default: the deployment's authoring connection)",
                ),
                ("provider", "Provider route of that connection"),
                (
                    "model",
                    "Authoring agent model, e.g. gpt/gpt-6-astra or claude/opus-5.5; its family selects the agent "
                    "runtime (default: the deployment's)",
                ),
                ("effort", "Thinking effort of the authoring agent, e.g. high"),
            ):
                command.add_argument("--" + key, help=text)
            if name == "continue":
                command.add_argument(
                    "--resume",
                    help="Retained author run id from job.result.id; omit it for the first change to a task edit draft",
                )
                command.add_argument(
                    "--prompt-file", required=True, type=Path, help="Text file with your answer or requested change"
                )
                command.add_argument(
                    "--edit-scene",
                    action="store_true",
                    help="Allow the scene itself to change, not only the task's rules and configuration",
                )
            else:
                command.add_argument("--source", required=True, type=Path, help="Task Input ZIP or directory")
                command.add_argument(
                    "--appearance-rounds",
                    type=int,
                    choices=range(MIN_ROUNDS, MAX_ROUNDS + 1),
                    help=f"Override appearance review rounds (package default: {AppearanceOptions.rounds})",
                )
                command.add_argument(
                    "--allow-early-finish",
                    action=argparse.BooleanOptionalAction,
                    help="Allow optional appearance work to end before all rounds (default: allowed)",
                )
        if name == "evaluate":
            command.add_argument("--profile", required=True, help="Policy profile to run, e.g. vlm or centralized")
            add_vlm_options(command)
            add_image_threshold_option(command, IMAGE_THRESHOLD_HELP)
            add_give_up_option(command)
            command.add_argument("--results-root", type=Path, help="Result directory on the simulation server")
            selection = command.add_mutually_exclusive_group(required=True)
            selection.add_argument("--package", type=Path, help="Saved task package to open")
            selection.add_argument("--task-id", help="A task privately saved in this project")
            command.add_argument("--version", help="Required with --task-id")
            command.add_argument("--assets-root", type=Path, help="Shared resources for --package")
    artifacts = add_command("artifacts", "List the output files of a build or evaluation job")
    artifacts.add_argument("job", help="Job ID")
    artifacts.add_argument("--profiles", required=True, type=Path, help=PROFILES_HELP)
    edit = add_command("edit", "Derive an editable draft from a saved version without changing it")
    edit.add_argument("--profiles", required=True, type=Path, help=PROFILES_HELP)
    edit.add_argument("--project", required=True, help="Studio project ID")
    edit.add_argument("--task-id", required=True, help="ID of the saved task")
    edit.add_argument("--version", required=True, help="Saved version to start from")
    edit.add_argument("--expected-draft", required=True, help="Current active draft ID or null from task state")
    for name, command in commands.choices.items():
        command.add_argument("--state", type=Path, default=argparse.SUPPRESS, help=STATE_HELP)
        if name in (command_progs or {}):
            command.prog = command_progs[name]
    args = parser.parse_args(argv)
    if args.command == "project" and args.full_zip is not None and args.profiles is None:
        parser.error("--import requires --profiles")
    if args.command == "policy-options" and bool(args.task_id) != bool(args.version):
        parser.error("--task-id and --version must be supplied together")
    if args.command == "evaluate":
        if bool(args.task_id) != bool(args.version):
            parser.error("--task-id and --version must be supplied together")
        if args.assets_root and not args.package:
            parser.error("--assets-root requires --package")
    handler = {
        "web": start_web,
        "worker": start_worker,
        "project": create_project,
        "projects": list_projects,
        "jobs": list_jobs,
        "status": show_job,
        "events": list_events,
        "cancel": cancel_job,
        "edit": edit_task,
        "policy-options": match_policies,
        "policy-services": policy_services,
        "environment-show": show_environment,
        "environment-check": check_environment,
        "environment-save": save_environment,
        "artifacts": list_artifacts,
        "evaluate": queue_evaluation,
        "task-state": show_task_state,
        "review": show_review,
        "author": queue_build,
        "continue": continue_build,
        "save": save_task,
        "export": export_task,
    }[args.command]
    if args.command in ("web", "worker"):
        return handler(args)
    result = handler(args)
    print(json.dumps(result, indent=2))
    if args.command == "environment-check" and result["status"] != "passed":
        return 1
    return 0
