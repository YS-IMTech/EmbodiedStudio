"""Options, help texts and the error prefix that several CLI commands share."""

import argparse

from embodied_studio.authoring.review.quality_budget import PHYSICAL_VALIDATION_MODES, QualityOptions
from embodied_studio.models.service.settings import DEFAULT_EVALUATION_IMAGE_THRESHOLD

# Every CLI error starts with the console command's name.
ERROR_PREFIX = "embodied-studio: "
# Help texts that more than one command shows.
BENCHMARK_ROOT_HELP = "Benchmark installation directory (default: EMBODIED_STUDIO_BENCHMARKS or datasets/robocha-40)"
TASK_CACHE_HELP = "Cache for task archives (default: ~/.cache/embodied-studio/tasks)"
PROFILES_HELP = "Deployment profile (profiles.json) from environment configure"
IMAGE_THRESHOLD_HELP = (
    "Compact the model's history before a request exceeds this image count "
    f"(default: {DEFAULT_EVALUATION_IMAGE_THRESHOLD})"
)
# The Studio state directory of the Studio commands and studio start.
STATE_DIRECTORY = "runtime/studio"
STATE_HELP = f"Studio state directory (default: {STATE_DIRECTORY})"


def add_vlm_options(command, *extra):
    """The evaluated model's selection options, then ``extra`` (name, help) pairs; help calls the model an MLLM."""
    for key, text in (
        ("vlm-model", "Evaluated model, e.g. gpt/gpt-6-astra"),
        (
            "vlm-model-family",
            "Client family of the evaluated model: gpt, claude, kimi, grok or gemini (default: the connection's)",
        ),
        ("vlm-effort", "Thinking effort of the evaluated model"),
        ("vlm-planning-mode", "Robot motion mode: eef_step or curobo_continuous"),
        ("vlm-connection", "Connection that runs the evaluated model"),
        ("vlm-provider", "Provider route of that connection"),
        *extra,
    ):
        command.add_argument(f"--{key}", metavar=key.replace("vlm", "mllm").replace("-", "_").upper(), help=text)


def image_threshold(value):
    """A positive whole number of images, or null for native compaction: the client compacts on its own."""
    if value == "null":
        return value
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError("use a positive whole number of images, or null for native compaction")
    return int(value)


def add_image_threshold_option(command, text):
    command.add_argument("--compact-images", type=image_threshold, help=f"{text}; null for native compaction")


def chosen_compaction(images, tokens=None):
    """The compaction a command line names; an option it leaves out keeps the evaluation default."""
    chosen = {} if images is None else {"image_threshold": None if images == "null" else images}
    return chosen if tokens is None else {**chosen, "token_threshold": tokens}


def add_give_up_option(command):
    command.add_argument(
        "--vlm-allow-give-up",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow the MLLM give_up tool for this evaluation (default: disabled)",
    )


def add_quality_arguments(command):
    command.add_argument(
        "--appearance-critic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Independent appearance critic review (default for new builds: enabled)",
    )
    command.add_argument(
        "--author-self-review",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="One extra self-check by the authoring agent (default for new builds: disabled)",
    )
    command.add_argument(
        "--construction-seconds",
        type=float,
        default=None,
        help="Time limit for the whole build in seconds (default for new builds: no limit)",
    )
    command.add_argument(
        "--unlimited-quality-repairs", action="store_true", help="Allow unlimited post-qualification repair rounds"
    )
    command.add_argument(
        "--quality-review",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Independent task-quality review after basic qualification (default: enabled)",
    )
    command.add_argument(
        "--quality-repair-rounds",
        type=int,
        default=None,
        help=f"Maximum post-qualification repair rounds (default: {QualityOptions.max_repair_rounds})",
    )
    command.add_argument(
        "--quality-seconds",
        type=float,
        default=None,
        help=f"Post-qualification time budget, excluding human wait (default: {QualityOptions.max_seconds})",
    )
    command.add_argument(
        "--physical-validation",
        choices=PHYSICAL_VALIDATION_MODES,
        default=None,
        help=f"Physical proof scope (default: {QualityOptions.physical_validation} review, no new experiments)",
    )
    command.add_argument(
        "--physical-check",
        action="append",
        default=None,
        help="Selected check for custom mode; repeat for multiple checks",
    )
    command.add_argument(
        "--quality-validation-rounds",
        type=int,
        default=None,
        help="Separate evidence-collection rounds within the review deadline "
        f"(default: {QualityOptions.max_validation_rounds})",
    )
    command.add_argument(
        "--quality-evidence-supplements",
        type=int,
        default=None,
        help="Optional platform evidence count cap (default: no count cap; time budget applies)",
    )


def quality_body(args):
    fields = {
        "enabled": "quality_review",
        "max_repair_rounds": "quality_repair_rounds",
        "max_seconds": "quality_seconds",
        "max_evidence_supplements": "quality_evidence_supplements",
        "physical_validation": "physical_validation",
        "physical_checks": "physical_check",
        "max_validation_rounds": "quality_validation_rounds",
    }
    values = {field: getattr(args, name) for field, name in fields.items() if getattr(args, name, None) is not None}
    if getattr(args, "unlimited_quality_repairs", False):
        values["max_repair_rounds"] = None
    workflow = {
        field: getattr(args, name)
        for field, name in {
            "appearance_critic": "appearance_critic",
            "author_self_review": "author_self_review",
            "max_seconds": "construction_seconds",
        }.items()
        if getattr(args, name, None) is not None
    }
    return {**({"quality_review": values} if values else {}), **({"workflow": workflow} if workflow else {})}
