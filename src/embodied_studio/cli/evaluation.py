"""The benchmark, task request, task package, models list, models serve and eval run commands."""

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import signal
import sys

from embodied_studio.cli.arguments import (
    BENCHMARK_ROOT_HELP,
    ERROR_PREFIX,
    IMAGE_THRESHOLD_HELP,
    TASK_CACHE_HELP,
    add_give_up_option,
    add_image_threshold_option,
    add_vlm_options,
    chosen_compaction,
)
from embodied_studio.evaluation.evaluation import (
    EvaluationConfig,
    evaluation_plan,
    policy_server_plan,
    run_evaluation,
)
from embodied_studio.models.connections import PROVIDERS
from embodied_studio.models.providers.registry import DEFAULT_EFFORT
from embodied_studio.models.providers.selection import ADAPTERS
from embodied_studio.models.service.settings import DEFAULT_EVALUATION_IMAGE_THRESHOLD
from embodied_studio.resources.paths import runtime_root


def _package_directory(path, *, archives=False):
    """A saved task package given as its directory, the folder an archive unpacks to, or (if allowed) a ZIP."""
    import zipfile

    path = Path(path)
    if not path.exists():
        raise ValueError(f"--package not found: {path}")
    if archives and path.is_file() and zipfile.is_zipfile(path):
        return path
    if path.is_dir() and not (path / "task.json").is_file() and (path / "task" / "task.json").is_file():
        return path / "task"
    if not (path / "task.json").is_file():
        kinds = "the directory holding task.json" + (", or a task archive (.zip)" if archives else "")
        raise ValueError(f"--package needs a saved task package: {kinds}")
    return path


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def download_benchmark(args):
    from embodied_studio.tasks.catalog.benchmarks import install_benchmarks

    result = install_benchmarks(
        args.source, root=args.root, tasks=args.tasks, profile=args.profile, revision=args.revision
    )
    print(json.dumps(result, indent=2))
    return 0


def list_benchmark(args):
    from embodied_studio.tasks.catalog.benchmarks import list_benchmarks

    print(json.dumps(list_benchmarks(args.root), indent=2))
    return 0


def _request_source(source, action):
    """Apply ``action`` to a task specification directory, or to the directory its ZIP unpacks to."""
    from embodied_studio.tasks.task_request import check_archive_size, task_archive_directory

    if source.suffix.lower() != ".zip":
        return action(source)
    check_archive_size(source)
    from tempfile import gettempdir

    with task_archive_directory(source.read_bytes(), gettempdir()) as directory:
        return action(directory)


def validate_request(args):
    from embodied_studio.tasks.task_request import load_task_request

    result = _request_source(args.source, lambda directory: load_task_request(directory).summary())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def import_request(args):
    from embodied_studio.authoring.workspace import SceneWorkspace
    from embodied_studio.tasks.task_request import import_task_request

    workspace = SceneWorkspace.open(args.workspace)
    result = _request_source(args.source, lambda directory: import_task_request(workspace, directory))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def import_package(args):
    from embodied_studio.task_api import import_task

    result = import_task(args.source, args.output, assets_root=args.assets_root, cache=args.cache)
    print(json.dumps(result, indent=2))
    return 0


def inspect_package(args):
    """Print the manifest of a saved task package; an archive is verified like an installed benchmark package."""
    import zipfile

    from embodied_studio.tasks.core import inspect_task

    package = _package_directory(args.package, archives=True)
    if package.is_file():
        from embodied_studio.tasks.catalog.benchmarks import inspect_archive

        with zipfile.ZipFile(package) as archive:
            profile = "full" if "bundle.json" in archive.namelist() else "runtime"
        result = {**inspect_archive(package, profile=profile), "archive_profile": profile}
    else:
        result = inspect_task(package)
    print(json.dumps(result, indent=2))
    return 0


def register_package(args):
    from embodied_studio.tasks.core import register_task

    print(json.dumps(register_task(_package_directory(args.package), args.catalog), indent=2))
    return 0


def pack_package(args):
    if args.profile == "full":
        from embodied_studio.task_api import export_task

        result = export_task(args.package, args.output, profile="full", cache=args.cache)
    elif args.profile == "runtime":
        from embodied_studio.tasks.packages.package_input import pack_runtime

        result = pack_runtime(args.package, args.output, assets_root=args.assets_root, cache=args.cache)
    else:
        if args.cache is not None:
            raise ValueError("--cache belongs to the runtime and full profiles")
        from embodied_studio.resources.distribution import pack_task
        from embodied_studio.tasks.packages.package_input import default_assets_root

        result = pack_task(args.package, args.output, assets_root=args.assets_root or default_assets_root())
    print(json.dumps(result, indent=2))
    return 0


def fetch_package(args):
    from embodied_studio.resources.distribution import fetch_task

    print(json.dumps(fetch_task(args.source, args.cache), indent=2))
    return 0


def list_models(args):
    from embodied_studio.models.service.catalog import connection_capabilities
    from embodied_studio.models.service.settings import evaluation_selection

    if args.vlm_model is None and any(
        value is not None
        for value in (
            args.vlm_effort,
            args.compact_images,
            args.compact_tokens,
            args.vlm_model_family,
        )
    ):
        raise ValueError("Choose a model with --vlm-model before specifying Thinking, family or compaction")
    if not any((args.config, args.policy_config, args.vlm_connection, args.vlm_provider, args.vlm_model)):
        # Without a connection: the defaults recorded for known models, not what a connection offers.
        from embodied_studio.models.providers.registry import known_models

        print(json.dumps([model.document() for model in known_models()], indent=2))
        return 0
    settings = None
    if args.config is not None or args.policy_config is not None:
        config = EvaluationConfig.load(args.config, policy_config=args.policy_config)
        settings = config.resolved_policy_settings(bind_task=False)
    connection = args.vlm_connection or (settings or {}).get("connection")
    provider = args.vlm_provider or ((settings or {}).get("provider") if not args.vlm_connection else None)
    effort = None
    if args.vlm_model:
        requested_compaction = chosen_compaction(args.compact_images, args.compact_tokens)
        choice = evaluation_selection(effort=args.vlm_effort, compaction=requested_compaction)
        settings = {**(settings or {}), "compaction": choice["vlm_compaction"]}
        effort = choice["vlm_effort"]
        if args.compact_images is None:
            from embodied_studio.models.service.settings import cap_default_image_threshold

            proposal = {**settings, "model": args.vlm_model, "effort": effort}
            if args.vlm_model_family:
                proposal["model_family"] = args.vlm_model_family
            capped = cap_default_image_threshold(proposal, connection=connection, provider=provider)
            settings["compaction"] = capped["compaction"]
    with redirect_stdout(sys.stderr):
        result = connection_capabilities(
            connection,
            provider=provider,
            settings=settings,
            workspace=runtime_root() / "model-catalog",
            model=args.vlm_model,
            effort=effort,
            verify=args.vlm_model is not None,
            family=args.vlm_model_family,
        )
    print(json.dumps(result, indent=2))
    selected = next(
        (
            row
            for row in result["models"]
            if row["model"] == (result.get("defaults") or {}).get("model", args.vlm_model)
        ),
        {},
    )
    # A verification that found no image input is a failed check.
    return int(args.vlm_model is not None and selected.get("validation_status") == "no_image_input")


def _evaluation_config(args):
    """The configuration of eval run or models serve, and the compaction its options request."""
    overrides = {
        key: value
        for key, value in vars(args).items()
        if key
        not in (
            "command",
            "config",
            "dry_run",
            "run_id",
            "worker_lock_fd",
            "benchmark_tasks",
            "tasks_root",
            "compact_images",
            "compact_tokens",
        )
    }
    compaction = chosen_compaction(args.compact_images, args.compact_tokens)
    if compaction:
        overrides["vlm_compaction"] = compaction
    if overrides.get("results_root"):
        overrides["results_root"] = str(Path(overrides["results_root"]).expanduser().absolute())
    elif args.config is None:
        overrides["results_root"] = str(Path("results").absolute())
    if args.config is None and args.task_package:
        from embodied_studio.tasks.core import inspect_task
        from embodied_studio.tasks.packages.package_input import resolve_task_input

        resolved = resolve_task_input(args.task_package, assets_root=args.assets_root, cache=args.task_cache)
        manifest = inspect_task(resolved["package"])
        if args.seed is None:
            overrides["seed"] = manifest["seed"]
        if args.env_config is None:
            overrides["env_config"] = manifest["environment"]
    return EvaluationConfig.load(args.config, **overrides), compaction


def evaluate(args):
    from embodied_studio.models.service.catalog import connection_capabilities, validate_selection
    from embodied_studio.models.service.settings import evaluation_selection

    config, compaction = _evaluation_config(args)
    new_evaluation = args.config is None and config.policy_config is None
    if new_evaluation:
        config = replace(
            config,
            **evaluation_selection(
                model=config.vlm_model,
                effort=config.vlm_effort,
                compaction=config.vlm_compaction,
            ),
        )
        if args.compact_images is None and config.vlm_model and config.vlm_endpoint is None:
            from embodied_studio.models.service.settings import cap_default_image_threshold

            proposal = {
                "model": config.vlm_model,
                "effort": config.vlm_effort,
                "compaction": config.vlm_compaction,
            }
            if config.vlm_model_family:
                proposal["model_family"] = config.vlm_model_family
            capped = cap_default_image_threshold(
                proposal, connection=config.vlm_connection, provider=config.vlm_provider
            )
            config = replace(config, vlm_compaction=capped["compaction"])
    selection_changed = any(
        (
            args.vlm_model,
            args.vlm_model_family,
            args.vlm_effort,
            args.vlm_connection,
            args.vlm_provider,
            compaction,
        )
    )
    if not args.dry_run and (new_evaluation or selection_changed):
        settings = config.resolved_policy_settings(bind_task=False)
        # The first run of a model and Thinking level on a connection verifies them with one request.
        with redirect_stdout(sys.stderr):
            catalog = connection_capabilities(
                settings.get("connection"),
                provider=settings.get("provider"),
                settings=settings,
                workspace=runtime_root() / "model-catalog",
                model=settings["model"],
                effort=settings["effort"],
            )
        validate_selection(
            catalog["models"], settings["model"], settings["effort"], compaction=settings.get("compaction")
        )
    # SIGTERM stops a run like Ctrl+C, so each simulator's model service conversation is closed.
    signal.signal(signal.SIGTERM, _interrupt)
    if args.benchmark_tasks:
        if args.task_package or args.tasks or args.run_id or args.worker_lock_fd is not None:
            raise ValueError("--tasks selects a benchmark batch; omit single-task package/name/run-id options")
        from embodied_studio.evaluation.benchmark_evaluation import evaluate_benchmarks

        result = evaluate_benchmarks(config, tasks=args.benchmark_tasks, root=args.tasks_root, dry_run=args.dry_run)
        print(json.dumps(result, indent=2))
        return 1 if result["failed"] else 0
    if args.dry_run:
        print(json.dumps({"config": asdict(config), "plans": evaluation_plan(config, run_id=args.run_id)}, indent=2))
        return 0
    fds = () if args.worker_lock_fd is None else (args.worker_lock_fd,)
    for report in run_evaluation(config, run_id=args.run_id, inherited_fds=fds):
        print(
            json.dumps(
                {
                    "task": report["plan"]["task"],
                    "status": report["status"],
                    "result_file": report["plan"]["result_file"],
                    "result": report["result"],
                }
            )
        )
    return 0


def serve_model(args):
    config, _ = _evaluation_config(args)
    plan = policy_server_plan(config)
    if args.dry_run:
        print(json.dumps({"config": asdict(config), "plan": plan}, indent=2))
        return 0
    os.chdir(plan["cwd"])
    os.execvpe(plan["command"][0], plan["command"], {**os.environ, **plan["environment"]})


def main(argv=None):
    parser = argparse.ArgumentParser(prog="embodied-studio")
    commands = parser.add_subparsers(dest="command", required=True)

    def add_command(parent, name, summary, **options):
        return parent.add_parser(name, help=summary, description=summary, **options)

    benchmark = add_command(commands, "benchmark", "Install and list benchmark task packages")
    benchmark_commands = benchmark.add_subparsers(dest="benchmark_command", required=True)
    download = add_command(benchmark_commands, "download", "Download and install RoboCha-40 task packages")
    download.add_argument(
        "--source",
        help="Override the official RoboCha-40 source with a local collection, HTTPS collection or hf://owner/dataset",
    )
    download.add_argument("--tasks", default="all", help="all, one task ID, or comma-separated IDs (default: all)")
    download.add_argument(
        "--profile",
        choices=("runtime", "full"),
        default="runtime",
        help="Runtime packages for evaluation or Full editable ones (default: runtime)",
    )
    download.add_argument("--root", type=Path, help=BENCHMARK_ROOT_HELP)
    download.add_argument("--revision", help="Optional Hugging Face dataset revision")
    add_command(benchmark_commands, "list", "List installed RoboCha-40 task packages").add_argument(
        "--root", type=Path, help=BENCHMARK_ROOT_HELP
    )
    request = add_command(
        commands, "request", "Validate or import a task specification", prog="embodied-studio task request"
    )
    request_commands = request.add_subparsers(dest="request_command", required=True)
    for name, summary in (
        ("validate", "Check a task specification without building it or calling a model"),
        ("import", "Copy a validated task specification into a scene workspace"),
    ):
        command = add_command(request_commands, name, summary)
        command.add_argument("--source", required=True, type=Path, help="Task Input ZIP or directory")
        if name == "import":
            command.add_argument("--workspace", required=True, type=Path, help="Existing scene workspace")
    models = add_command(
        commands,
        "models",
        "List a connection's models with their status, or verify one model with one request",
        prog="embodied-studio models list",
    )
    models.add_argument("--config", type=Path, help="Optional config for live model-host capability discovery")
    models.add_argument("--policy-config", help="MLLM policy settings JSON, e.g. configs/policies/gpt.json")
    models.add_argument(
        "--vlm-connection",
        metavar="MLLM_CONNECTION",
        help="Connection ID from models connections list; prints its full catalogue",
    )
    models.add_argument("--vlm-provider", choices=PROVIDERS, help="Provider route of the connection")
    models.add_argument(
        "--vlm-model",
        metavar="MLLM_MODEL",
        help="Verify one model on the selected connection with one request and record the result",
    )
    models.add_argument(
        "--vlm-model-family",
        choices=tuple(ADAPTERS),
        help="Client family of a model the catalogue does not list (default: the connection's)",
    )
    models.add_argument(
        "--vlm-effort",
        metavar="MLLM_EFFORT",
        help=f"Thinking effort to verify (default: {DEFAULT_EFFORT})",
    )
    add_image_threshold_option(models, f"Image threshold to verify (default: {DEFAULT_EVALUATION_IMAGE_THRESHOLD})")
    models.add_argument("--compact-tokens", type=json.loads, help="GPT token count")
    task = add_command(commands, "task", "Save, inspect or explicitly register a fixed task")
    task_commands = task.add_subparsers(dest="task_command", required=True)
    task_import = add_command(task_commands, "import", "Create an editable draft from a Full or Runtime package")
    task_import.add_argument("--source", required=True, type=Path, help="Full or Runtime task package to import")
    task_import.add_argument("--output", required=True, type=Path, help="New directory for the editable draft")
    task_import.add_argument("--assets-root", type=Path, help="Shared assets for a package that does not bundle them")
    task_import.add_argument("--cache", type=Path, help=TASK_CACHE_HELP)
    inspect = add_command(task_commands, "inspect", "Verify a saved task package and print its manifest")
    inspect.add_argument(
        "--package", required=True, type=Path, help="Saved task package directory or task archive (.zip)"
    )
    register = add_command(task_commands, "register", "Register a saved task package in a local task catalog")
    register.add_argument("--package", required=True, type=Path, help="Saved task package directory")
    register.add_argument("--catalog", required=True, type=Path, help="Task catalog JSON; created if missing")
    pack = add_command(task_commands, "pack", "Bundle a task and its declared shared assets")
    pack.add_argument("--package", required=True, type=Path, help="Saved task package, or an editable draft for full")
    pack.add_argument("--assets-root", type=Path, help="Shared assets declared by the task")
    pack.add_argument("--output", required=True, type=Path, help="New ZIP archive path")
    pack.add_argument(
        "--profile",
        choices=("saved", "runtime", "full"),
        default="runtime",
        help="saved: the package as is; runtime: for evaluation; full: keeps the editable build project",
    )
    pack.add_argument("--cache", type=Path, help="Cache for source archives or draft snapshots")
    fetch = add_command(task_commands, "fetch", "Verify and cache a trusted local or HTTPS task bundle")
    fetch.add_argument("--source", required=True, help="Local archive path or HTTPS URL")
    fetch.add_argument("--cache", required=True, type=Path, help="Cache directory for the verified task")
    for name in ("eval", "serve"):
        prog, summary = {
            "eval": ("embodied-studio eval run", "Evaluate an MLLM policy on a saved task or RoboCha-40 tasks"),
            "serve": ("embodied-studio models serve", "Start the model service that runs the evaluated model"),
        }[name]
        command = add_command(commands, name, summary, prog=prog)
        command.add_argument("--config", type=Path, help="Optional evaluation defaults")
        add_image_threshold_option(command, IMAGE_THRESHOLD_HELP)
        command.add_argument("--compact-tokens", type=json.loads, help="GPT token count; omit for native auto")
        command.add_argument(
            "--task", action="append", dest="tasks", help="Optional name check against the selected saved package"
        )
        command.add_argument("--policy-config", help="MLLM policy settings JSON, e.g. configs/policies/gpt.json")
        add_vlm_options(
            command,
            ("vlm-route", "Policy route, e.g. centralized; auto picks one from the task"),
            ("vlm-endpoint", "WebSocket URL of a running model service"),
        )
        for key, text in (
            ("env-config", "Simulation environment, e.g. arx_x5 or r1pro"),
            ("policy-host", "Model service host"),
            ("sim-python", "Python of the simulator environment"),
            ("policy-python", "Python that runs the model service"),
            ("sim-gpu", "GPU index for the simulation"),
            ("task-package", "Saved task package: directory, ZIP archive or HTTPS URL"),
            ("task-cache", TASK_CACHE_HELP),
            ("assets-root", "Shared robot assets for the task package"),
            ("results-root", "Results directory (default without --config: ./results)"),
        ):
            command.add_argument(f"--{key}", help=text)
        for key, text in (
            ("episodes", "Episodes to run per task"),
            ("seed", "Simulation seed"),
            ("policy-port", "Model service port"),
        ):
            command.add_argument(f"--{key}", type=int, help=text)
        command.add_argument(
            "--dry-run", action="store_true", help="Resolve commands without loading simulation/models"
        )
        if name == "eval":
            command.add_argument(
                "--tasks", dest="benchmark_tasks", help="RoboCha-40 tasks to evaluate: all, R01 or R01,D01,R02"
            )
            command.add_argument("--tasks-root", type=Path, help=BENCHMARK_ROOT_HELP)
            add_give_up_option(command)
            command.add_argument(
                "--run-id", help="Unique identity for this evaluation; existing results are never reused"
            )
            command.add_argument("--worker-lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command == "benchmark":
        handler = {"download": download_benchmark, "list": list_benchmark}[args.benchmark_command]
    elif args.command == "request":
        handler = {"validate": validate_request, "import": import_request}[args.request_command]
    elif args.command == "task":
        handler = {
            "import": import_package,
            "inspect": inspect_package,
            "register": register_package,
            "pack": pack_package,
            "fetch": fetch_package,
        }[args.task_command]
    else:
        handler = {"models": list_models, "eval": evaluate, "serve": serve_model}[args.command]
    try:
        return handler(args)
    except KeyboardInterrupt:
        if args.command not in ("eval", "serve"):
            raise
        print(ERROR_PREFIX + "evaluation interrupted", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(f"{ERROR_PREFIX}{exc}", file=sys.stderr)
        return 1
