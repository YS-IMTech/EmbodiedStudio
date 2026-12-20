"""Bind reset state to exact native bodies without resetting articulation links twice."""

from __future__ import annotations

from embodied_studio.simulation.physics.articulation.mechanism import articulation_prim_paths
from embodied_studio.simulation.state.tensor_reset import ResetError, host_copy, native_indices, native_like


def initialize_dynamic_volume_targets(views):
    """Initialize the free-node mask for the bridge's dynamic volume bodies.

    PhysX's uninitialized target buffer can contain zeros; writing those zeros
    later pins every node to the origin. IsaacLab explicitly initializes the
    last component to 1 (free). These adapters expose no kinematic-node control.
    This initialization occurs before the initial state is captured.
    """
    initialized = []
    for name, (kind, view) in views.items():
        if kind != "volume":
            continue
        prototype = view.get_simulation_nodal_kinematic_targets()
        values = host_copy(prototype)
        positions = host_copy(view.get_simulation_nodal_positions())
        if values.shape != (*positions.shape[:-1], 4):
            raise ResetError(f"Invalid native volume target shape: {name}")
        values[..., :3] = positions
        values[..., 3] = 1.0
        if (
            view.set_simulation_nodal_kinematic_targets(
                native_like(values, prototype), native_indices(view.count, prototype)
            )
            is False
        ):
            raise ResetError(f"Cannot initialize dynamic volume node flags: {name}")
        initialized.append(name)
    return initialized


def remap_path(path: str, root: str) -> str:
    if path != "/Scene" and not path.startswith("/Scene/"):
        raise ResetError(f"Configured component is outside the authored scene: {path}")
    if not root.startswith("/") or root.endswith("/") or any(c in root for c in "*[]?"):
        raise ResetError("Select an exact absolute native scene root")
    return root + path[len("/Scene") :]


def authored_path(path: str, root: str) -> str:
    """The /Scene path of a native path under root: the inverse of remap_path."""
    if path != root and not path.startswith(root + "/"):
        raise ResetError(f"Native path is outside the scene root {root}: {path}")
    return "/Scene" + path[len(root) :]


def bind_reset_views(simulation_view, config: dict, *, root: str = "/Scene") -> dict:
    """Call after native initialization. Slender strands use their actual rigid links.

    Liquid uses the stage/timeline lifecycle separately. This function does not
    query deprecated particle-cloth tensors or invent a liquid tensor interface.
    No view may match extra objects, even when its first body looks correct.
    """
    views, links = {}, set()
    if config.get("articulations"):
        for component, native_path in articulation_prim_paths(config).items():
            path = remap_path(native_path, root)
            view = simulation_view.create_articulation_view(path)
            if view.count != 1 or list(view.prim_paths) != [path]:
                raise ResetError(f"Native articulation does not match its exact path: {path}")
            actual_links = set(view.link_paths[0])
            if links.intersection(actual_links):
                raise ResetError("Articulations unexpectedly share native links")
            links.update(actual_links)
            views[component] = ("articulation", view)
    expected_bodies = {remap_path(path, root) for path in config["bodies"]}
    if not links <= expected_bodies:
        raise ResetError("An articulation contains bodies outside the fixed configuration")
    for component in config["bodies"]:
        path = remap_path(component, root)
        if path in links:
            continue
        view = simulation_view.create_rigid_body_view(path)
        if view.count != 1 or list(view.prim_paths) != [path]:
            raise ResetError(f"Missing or unexpected native rigid body: {path}")
        views[component] = ("rigid", view)
    for kind in ("surface", "volume"):
        for component in config.get(kind + "_bodies", {}):
            path = remap_path(component, root)
            view = getattr(simulation_view, f"create_{kind}_deformable_body_view")(path)
            if view.count != 1 or list(view.prim_paths) != [path]:
                raise ResetError(f"Missing or unexpected native {kind} body: {path}")
            if component in views:
                raise ResetError(f"Multiple physics representations target one component: {component}")
            views[component] = (kind, view)
    return views
