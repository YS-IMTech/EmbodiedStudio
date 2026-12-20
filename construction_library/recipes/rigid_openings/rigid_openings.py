"""Editable Blender solids and openings; physical qualification is separate.

Call within Blender; do not import into the simulator. Units are metres.
Export through Studio's build worker.
"""

import bpy
from mathutils import Vector


def box(name, center, dimensions, collection, *, parent=None, material=None):
    if not name.startswith("SM_") or min(dimensions) <= 0:
        raise ValueError("Use an SM_ name and positive dimensions in metres")
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.name = name
    obj.data.name = name + "_Mesh"
    obj.dimensions = dimensions
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for previous in list(obj.users_collection):
        previous.objects.unlink(obj)
    collection.objects.link(obj)
    if parent:
        world = obj.matrix_world.copy()
        obj.parent = parent
        obj.matrix_world = world
    if material:
        obj.data.materials.append(material)
    return obj


def round_opening(solid, name, center, radius, depth, cutters, *, segments=64):
    """Z-axis through-cut; caller must span the whole thickness with the cutter."""
    if radius <= 0 or depth <= 0 or segments < 16:
        raise ValueError("Use positive metre dimensions and at least 16 radial segments")
    bpy.ops.mesh.primitive_cylinder_add(vertices=segments, radius=radius, depth=depth, location=center)
    cutter = bpy.context.object
    cutter.name = "CUT_" + name
    cutter.data.name = cutter.name + "_Mesh"
    for previous in list(cutter.users_collection):
        previous.objects.unlink(cutter)
    cutters.objects.link(cutter)
    modifier = solid.modifiers.new("Through opening " + name, "BOOLEAN")
    modifier.operation = "DIFFERENCE"
    modifier.solver = "EXACT"
    modifier.object = cutter
    cutter.hide_render = True
    cutter.hide_set(True)
    cutter.display_type = "WIRE"
    cutter["purpose"] = "Editable operand; excluded from collision and exported visible geometry"
    return modifier


def check_clear_ray(solid, world_origin, world_direction, distance):
    """Check evaluated geometry, not cutter existence; does not test a sphere."""
    bpy.context.view_layer.update()
    evaluated = solid.evaluated_get(bpy.context.evaluated_depsgraph_get())
    inverse = solid.matrix_world.inverted()
    origin = inverse @ Vector(world_origin)
    direction = inverse.to_3x3() @ Vector(world_direction)
    if (solid.scale - Vector((1, 1, 1))).length > 1e-6:
        raise ValueError("Apply scale before checking metre distances")
    hit, *_ = evaluated.ray_cast(origin, direction.normalized(), distance=distance)
    if hit:
        raise ValueError(f"Opening ray is obstructed: {solid.name}")


def open_box(name, center, inside, wall, collection, *, parent=None, material=None):
    """Five separate solid pieces preserve an open top and concave interior.

    Center is the internal cavity center. A moving container needs one rigid
    parent, with child colliders; do not make five independent rigid bodies.
    """
    x, y, z = center
    width, length, height = inside
    if min(inside) <= 0 or wall <= 0:
        raise ValueError("Use positive cavity dimensions and wall thickness")
    pieces = [("Bottom", (x, y, z - height / 2 - wall / 2), (width + 2 * wall, length + 2 * wall, wall))]
    for sign in (-1, 1):
        pieces.extend(
            [
                (f"X{sign}", (x + sign * (width + wall) / 2, y, z), (wall, length + 2 * wall, height)),
                (f"Y{sign}", (x, y + sign * (length + wall) / 2, z), (width, wall, height)),
            ]
        )
    return [
        box(f"SM_{name}_{suffix}", pos, size, collection, parent=parent, material=material)
        for suffix, pos, size in pieces
    ]
