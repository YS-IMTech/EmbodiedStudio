"""Explicit native rigid-body controls, with no inferred stability presets."""

import math

from embodied_studio.simulation.physics.physics import FLOAT32_MAX
from embodied_studio.simulation.state.reset_bindings import remap_path

BODY_ATTRIBUTES = {"contact_slop_coefficient": "contactSlopCoefficient"}
MASS_PROPERTIES = {
    "center_of_mass_m": "centerOfMass",
    "diagonal_inertia_kg_m2": "diagonalInertia",
    "principal_axes_wxyz": "principalAxes",
}


def mass_properties(body):
    """Explicit local-frame inertia, including links without collision shapes."""
    if "mass_properties" not in body:
        return {}
    properties = body["mass_properties"]
    if not isinstance(properties, dict) or properties.keys() != MASS_PROPERTIES.keys():
        raise ValueError("mass_properties requires center_of_mass_m, diagonal_inertia_kg_m2 and principal_axes_wxyz")
    for name, values in properties.items():
        size = 4 if name == "principal_axes_wxyz" else 3
        if not isinstance(values, (list, tuple)) or len(values) != size:
            raise ValueError(f"{name} needs {size} local-frame components")
        if any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > FLOAT32_MAX for v in values):
            raise ValueError(f"{name} must contain finite float32 components")
    if any(v <= 0 for v in properties["diagonal_inertia_kg_m2"]):
        raise ValueError("Explicit diagonal inertia must be positive; zero invokes native inference")
    if not math.isclose(math.hypot(*properties["principal_axes_wxyz"]), 1, rel_tol=0, abs_tol=1e-5):
        raise ValueError("principal_axes_wxyz must be a unit quaternion")
    return properties


def apply_mass_properties(api, body):
    from pxr import Gf

    properties = mass_properties(body)
    if properties:
        api.CreateCenterOfMassAttr(Gf.Vec3f(*properties["center_of_mass_m"]))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*properties["diagonal_inertia_kg_m2"]))
        w, x, y, z = properties["principal_axes_wxyz"]
        api.CreatePrincipalAxesAttr(Gf.Quatf(w, Gf.Vec3f(x, y, z)))


def _inspect_mass_properties(prim, expected, source):
    actual = {}
    for name, value in expected.items():
        native = prim.GetAttribute("physics:" + MASS_PROPERTIES[name]).Get()
        if name == "principal_axes_wxyz" and native is not None:
            native = (native.GetReal(), *native.GetImaginary())
        try:
            components = [float(v) for v in native]
        except (TypeError, ValueError):
            components = []
        if len(components) != len(value) or any(
            not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12) for a, b in zip(components, value)
        ):
            raise ValueError(f"Saved native mass property differs from requested {source}.{name}")
        actual[name] = components
    return actual


def body_overrides(body):
    selected = {key: body[key] for key in BODY_ATTRIBUTES if key in body}
    for key, value in selected.items():
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= FLOAT32_MAX:
            raise ValueError(f"{key} must be a finite nonnegative float32 value")
    return selected


def _body_prim(stage, source, root):
    prim = stage.GetPrimAtPath(remap_path(source, root))
    if not prim:
        raise ValueError(f"Missing configured rigid body: {source}")
    return prim


def inspect_body_controls(stage, config, *, root="/Scene"):
    """Verify explicit USD attributes after authoring or mounting a saved scene."""
    records = {}
    for source, body in config["bodies"].items():
        expected = body_overrides(body)
        inertia = mass_properties(body)
        if not expected and not inertia:
            continue
        prim = _body_prim(stage, source, root)
        actual = {key: prim.GetAttribute("physxRigidBody:" + BODY_ATTRIBUTES[key]).Get() for key in expected}
        for key, value in expected.items():
            if type(actual[key]) not in (float, int) or not math.isclose(
                actual[key],
                value,
                rel_tol=1e-6,
                abs_tol=1e-12,
            ):
                raise ValueError(f"Saved native body setting differs from requested {source}.{key}")
        if inertia:
            actual["mass_properties"] = _inspect_mass_properties(prim, inertia, source)
        records[source] = actual
    return records


def inspect_kinematic_bodies(stage, config, *, root="/Scene"):
    """Check body mode on saved load/reset; never convert a payload at runtime."""
    records = {}
    for source, body in config["bodies"].items():
        actual = _body_prim(stage, source, root).GetAttribute("physics:kinematicEnabled").Get()
        expected = body.get("kinematic", False)
        if type(actual) is not bool or actual != expected:
            raise ValueError(f"Saved native kinematic mode differs from requested {source}")
        records[source] = actual
    return records
