"""Explicit surface-material units, independent of appearance and contact offsets.

PhysX 107.3 multiplies its surface bending coefficient by thickness cubed, so
``bending_rigidity_n_m`` is divided by thickness cubed into that native coefficient.
"""

from embodied_studio.simulation.physics.physics import FLOAT32_MAX, positive, require_fields, require_number

MATERIAL_FIELDS = "youngs_modulus_pa poissons_ratio dynamic_friction thickness_m"


def resolve_surface_material(material):
    """Validate and return native parameters without changing the saved input."""
    if not isinstance(material, dict):
        raise ValueError("Provide a surface material mapping")
    require_fields(material, MATERIAL_FIELDS + " bending_rigidity_n_m", "surface material")
    for key in ("youngs_modulus_pa", "thickness_m"):
        positive(material[key], key)
    require_number(material["poissons_ratio"], "Poisson ratio", minimum=0, maximum=0.499)
    require_number(material["dynamic_friction"], "dynamic friction", minimum=0)
    require_number(material["bending_rigidity_n_m"], "bending_rigidity_n_m", minimum=0)
    try:
        coefficient = material["bending_rigidity_n_m"] / material["thickness_m"] ** 3
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Surface thickness cannot represent the requested bending rigidity") from exc
    # The native material is stored as a USD float, so overflow must be caught
    # before launching Kit. Do not clip or replace a requested value.
    require_number(coefficient, "resolved native bending coefficient", minimum=0, maximum=FLOAT32_MAX)
    return {**{key: material[key] for key in MATERIAL_FIELDS.split()}, "bend_stiffness": coefficient}
