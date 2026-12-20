"""Resolve the installed source tree, immutable data, and writable user state."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def resource_root() -> Path:
    checkout = PACKAGE_ROOT.parent.parent
    if (checkout / "pyproject.toml").is_file() and PACKAGE_ROOT.parent.name == "src":
        return checkout
    bundled = PACKAGE_ROOT / "resources" / "data"
    if bundled.is_dir():
        return bundled
    raise FileNotFoundError("Embodied Studio resources are missing; reinstall the package")


def source_root(root=None) -> Path:
    root = Path(root) if root is not None else resource_root()
    if (root / "src/embodied_studio").is_dir():
        return root / "src"
    if root == resource_root():
        return PACKAGE_ROOT.parent
    return root


def simulator_import_root(root=None) -> Path:
    """The directory a simulator interpreter imports this installation from: the package and nothing else.

    A checkout's ``src`` holds only the package. An installed package lives in the Studio environment's
    site-packages, whose NumPy and other compiled modules would come before the simulator environment's
    own on PYTHONPATH and break its imports, so a directory with a link to the package is used instead.
    """
    source = source_root(root)
    if source != PACKAGE_ROOT.parent or (source.parent / "pyproject.toml").is_file():
        return source
    target = source.parent / "embodied-studio-import"
    link = target / PACKAGE_ROOT.name
    try:
        if not (link.is_symlink() and link.resolve() == PACKAGE_ROOT):
            target.mkdir(exist_ok=True)
            staging = target / f".{PACKAGE_ROOT.name}-{os.getpid()}"
            staging.unlink(missing_ok=True)
            staging.symlink_to(PACKAGE_ROOT, target_is_directory=True)
            os.replace(staging, link)
    except OSError:
        # A read-only environment imports from site-packages itself rather than failing every launch.
        return source
    return target


def source_path(relative, root=None) -> Path:
    """Resolve a declared platform path, in a checkout or an installed wheel."""
    root = Path(root) if root is not None else resource_root()
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Platform paths must be relative and contained")
    candidate = root / relative
    if candidate.exists():
        return candidate
    if root == resource_root() and relative.parts[:2] == ("src", "embodied_studio"):
        return PACKAGE_ROOT.joinpath(*relative.parts[2:])
    return candidate


def runtime_root() -> Path:
    explicit = os.environ.get("EMBODIED_STUDIO_RUNTIME")
    if explicit:
        return Path(explicit).expanduser().resolve()
    resources = resource_root()
    return (resources if (resources / "pyproject.toml").is_file() else Path.cwd()) / "runtime"
