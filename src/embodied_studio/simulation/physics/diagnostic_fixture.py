"""Add isolated finite-force test equipment without editing the delivered asset.

The fixture is another retained Blender/configured candidate. Only its own rigid
articulation can be driven. All original asset paths, physics and states survive
unchanged; no cross-asset joint or hidden payload attachment is introduced.
"""

from copy import deepcopy
from pathlib import Path

from embodied_studio.simulation.physics.articulation.contact import ADAPTER as CONTACT_ADAPTER, validate_contact
from embodied_studio.simulation.physics.articulation.mechanism import ADAPTER as MECHANISM_ADAPTER, validate_mechanism
from embodied_studio.simulation.physics.deformable.surface import ADAPTER as SURFACE_ADAPTER, validate_surface
from embodied_studio.simulation.physics.deformable.volume import ADAPTER as VOLUME_ADAPTER, validate_volume
from embodied_studio.simulation.physics.physics import validate_physics
from embodied_studio.simulation.state.reset_bindings import remap_path

ROOT = "/Scene/DiagnosticFixture"
PLAN_KEY = "diagnostic_fixture_candidate_id"


def compose_config(source, fixture, operation):
    source, fixture = deepcopy(source), deepcopy(fixture)
    validate_mechanism(fixture)
    # Test equipment must not contain a substitute free payload.
    connected = {j[key] for j in fixture["joints"].values() for key in ("body0", "body1")} - {None}
    if set(fixture["bodies"]) != connected:
        raise ValueError("Diagnostic fixture bodies must all belong to its jointed test equipment")
    adapter = source.get("adapter")
    if adapter is None:
        validate_physics(source)
        source.update(adapter=MECHANISM_ADAPTER, experimental=True, articulations={}, joints={})
    elif adapter == MECHANISM_ADAPTER:
        validate_mechanism(source)
    elif adapter in {SURFACE_ADAPTER, VOLUME_ADAPTER}:
        kind = adapter.split("_", 1)[0]
        (validate_surface if kind == "surface" else validate_volume)(source)
        source.update(adapter=CONTACT_ADAPTER, deformable_kind=kind, articulations={}, joints={})
    elif adapter == CONTACT_ADAPTER:
        validate_contact(source)
    else:
        raise ValueError("Diagnostic fixtures compose with rigid, surface, volume and mixed-contact scenes")
    for key in ("bodies", "colliders", "articulations", "joints"):
        if any(p == ROOT or p.startswith(ROOT + "/") for p in source[key]):
            raise ValueError("The scene already uses the reserved DiagnosticFixture namespace")
    prefix = "diagnostic_fixture_"
    for name, value in fixture["materials"].items():
        if prefix + name in source["materials"]:
            raise ValueError("Diagnostic material namespace collision")
        source["materials"][prefix + name] = value
    for name, value in fixture["collision_profiles"].items():
        if prefix + name in source["collision_profiles"]:
            raise ValueError("Diagnostic collision-profile namespace collision")
        source["collision_profiles"][prefix + name] = {**value, "material": prefix + value["material"]}
    source["bodies"].update({remap_path(path, ROOT): value for path, value in fixture["bodies"].items()})
    source["colliders"].update({remap_path(path, ROOT): prefix + value for path, value in fixture["colliders"].items()})
    source["articulations"].update({remap_path(path, ROOT): value for path, value in fixture["articulations"].items()})
    source["joints"].update(
        {
            remap_path(path, ROOT): {
                **joint,
                "body0": remap_path(joint["body0"], ROOT) if joint["body0"] else None,
                "body1": remap_path(joint["body1"], ROOT),
            }
            for path, joint in fixture["joints"].items()
        }
    )
    expected = "probe-contact" if source["adapter"] == CONTACT_ADAPTER else "probe-mechanism"
    if operation != expected:
        raise ValueError(f"This scene and diagnostic fixture require {expected}")
    return (validate_contact if expected == "probe-contact" else validate_mechanism)(source)


def compose_stage(asset, fixture, destination):
    """Create a new USD layer with additive references after AppLauncher."""
    from pxr import Usd, UsdGeom, UsdPhysics

    original, equipment = Usd.Stage.Open(str(asset)), Usd.Stage.Open(str(fixture))
    if original is None or equipment is None or not original.GetPrimAtPath("/Scene"):
        raise ValueError("Cannot open source and diagnostic fixture USD")
    if original.GetPrimAtPath(ROOT):
        raise ValueError("Original geometry occupies the diagnostic fixture namespace")
    if UsdGeom.GetStageMetersPerUnit(original) != UsdGeom.GetStageMetersPerUnit(equipment) or UsdGeom.GetStageUpAxis(
        original
    ) != UsdGeom.GetStageUpAxis(equipment):
        raise ValueError("Source and diagnostic fixture units/axis must match")
    # Referred fixture physics stays inside /Scene; no additional world, solver,
    # robot or physics scene can silently alter the original environment.
    if any(p.IsA(UsdPhysics.Scene) for p in equipment.Traverse()):
        raise ValueError("Diagnostic equipment must not author an independent physics scene")
    combined = Usd.Stage.CreateNew(str(destination))
    combined.GetRootLayer().subLayerPaths = [str(Path(asset).resolve())]
    prim = combined.DefinePrim(ROOT, "Xform")
    prim.GetReferences().AddReference(str(Path(fixture).resolve()), "/Scene")
    UsdGeom.SetStageMetersPerUnit(combined, UsdGeom.GetStageMetersPerUnit(original))
    UsdGeom.SetStageUpAxis(combined, UsdGeom.GetStageUpAxis(original))
    combined.GetRootLayer().Save()
    return destination
