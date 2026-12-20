"""Check an installed agent runtime without authentication or inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from embodied_studio.models.agents.registry import AGENT_BACKENDS, agent_backend, agent_executable


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--agent-executable",
        type=Path,
        help="Agent runtime executable (default: EMBODIED_STUDIO_AGENT_EXECUTABLE, deployment or PATH)",
    )
    parser.add_argument(
        "--agent-backend", choices=sorted(AGENT_BACKENDS), help="Agent runtime backend (default: configs/agent.json)"
    )
    args = parser.parse_args(argv)
    executable = agent_executable(args.agent_executable, backend=args.agent_backend)
    if executable is None:
        parser.exit(1, "Install the agent runtime or pass --agent-executable\n")
    try:
        print(json.dumps(agent_backend(args.agent_backend).check_distribution(executable), indent=2))
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
