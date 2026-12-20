"""One user-facing CLI; thin adapters call the same services as Studio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from embodied_studio.cli.arguments import BENCHMARK_ROOT_HELP, ERROR_PREFIX

GROUPS = {
    "studio": ("start", "web", "worker", "project", "projects", "jobs", "status", "cancel", "events"),
    "environment": ("configure", "show", "check", "save"),
    "benchmark": ("download", "list", "status"),
    "models": ("connections", "list", "serve", "services", "options"),
    "task": (
        "build",
        "continue",
        "state",
        "review",
        "save",
        "edit",
        "export",
        "import",
        "inspect",
        "register",
        "pack",
        "fetch",
        "request",
        "tools",
    ),
    "eval": ("run", "submit"),
    "results": ("list", "show", "artifacts"),
}


def _studio(action, arguments, *, public_command=None):
    from embodied_studio.cli.studio import main

    arguments = list(arguments)
    state = []
    for index, value in enumerate(arguments):
        if value == "--state":
            if index + 1 == len(arguments):
                raise ValueError("--state requires a directory")
            state = arguments[index : index + 2]
            del arguments[index : index + 2]
            break
        if value.startswith("--state="):
            state = [value]
            del arguments[index]
            break
    return main([*state, action, *arguments], command_progs={action: public_command} if public_command else None)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="embodied-studio",
        description="Embodied Studio: author tasks and evaluate RoboCha-40 on one Linux GPU host.",
    )
    groups = parser.add_subparsers(dest="group", required=True)
    for name, actions in GROUPS.items():
        group = groups.add_parser(name, help=", ".join(actions))
        sub = group.add_subparsers(dest="action", required=True)
        for action in actions:
            sub.add_parser(action, add_help=False)
    args, remaining = parser.parse_known_args(argv)
    group, action = args.group, args.action

    def studio(internal_action, arguments):
        return _studio(internal_action, arguments, public_command=f"embodied-studio {group} {action}")

    try:
        if group == "studio":
            if action == "start":
                from embodied_studio.studio.launch import main as start

                return start(remaining)
            return studio(action, remaining)
        if group == "environment":
            if action == "configure":
                from embodied_studio.resources.runtime.deployment import main as configure

                return configure(remaining)
            return studio(f"environment-{action}", remaining)
        if group == "benchmark":
            if action == "status":
                from embodied_studio.tasks.catalog.robocha40 import material_status

                p = argparse.ArgumentParser(
                    prog="embodied-studio benchmark status",
                    description="Report which RoboCha-40 tasks and assets are installed",
                )
                p.add_argument("--root", type=Path, help=BENCHMARK_ROOT_HELP)
                options = p.parse_args(remaining)
                print(json.dumps(material_status(options.root), indent=2))
                return 0
            from embodied_studio.cli.evaluation import main as evaluation

            return evaluation(["benchmark", action, *remaining])
        if group == "models":
            if action == "connections":
                from embodied_studio.models.connections import main as connections

                return connections(remaining)
            if action in ("services", "options"):
                return studio("policy-services" if action == "services" else "policy-options", remaining)
            from embodied_studio.cli.evaluation import main as evaluation

            return evaluation(["models" if action == "list" else "serve", *remaining])
        if group == "task":
            shared = {
                "build": "author",
                "continue": "continue",
                "state": "task-state",
                "review": "review",
                "save": "save",
                "edit": "edit",
                "export": "export",
            }
            if action in shared:
                return studio(shared[action], remaining)
            if action == "tools":
                from embodied_studio.cli.authoring import main as authoring

                return authoring(remaining)
            from embodied_studio.cli.evaluation import main as evaluation

            return evaluation([*(["request"] if action == "request" else ["task", action]), *remaining])
        if group == "eval":
            if action == "submit":
                return studio("evaluate", remaining)
            from embodied_studio.cli.evaluation import main as evaluation

            return evaluation(["eval", *remaining])
        if group == "results":
            return studio({"list": "jobs", "show": "status", "artifacts": "artifacts"}[action], remaining)
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        print(f"{ERROR_PREFIX}{error}", file=sys.stderr)
        return 1
