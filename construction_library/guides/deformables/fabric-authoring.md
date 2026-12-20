# Fabric surfaces

Use the surface adapter for a sheet, garment panel or sewn bag wall. Keep the
input's outline, openings, seams, layers and initial folds. A towel, bedsheet and
canvas bag can share the solver without sharing a material or mesh.

## Keep three thicknesses separate

| Field | Meaning |
| --- | --- |
| Material `thickness_m` | Thickness used by the physical surface model |
| Body `rest_offset_m`, `contact_offset_m` | Rest separation and contact detection margin |
| Body `render_surface.thickness_m` | Optional visible shell, with no collision or mass |

Increasing a contact margin does not give the image a woven edge. Adding a
visible shell does not make the physical cloth stiffer. Choose compatible scales
so a folded render shell does not visibly overlap at the saved contact separation.

## Bending units

Give each material's bending as `bending_rigidity_n_m`, the bending rigidity in
N·m. The adapter divides it by `thickness_m ** 3` to get the native PhysX
surface coefficient.

The [PhysX 107.3 reference](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/deformables_beta/deformable_beta.html)
states that thickness cubed is incorporated in surface bending. Its plate example
uses `E / (12 * (1 - nu**2))` as the native coefficient, which is a rigidity of
`E * thickness_m**3 / (12 * (1 - nu**2))`. That is an isotropic-plate
estimate, not a calibrated universal cotton/towel default.

For example, rigidity `0.00001 N·m` and thickness `0.001 m` resolve to native
coefficient `10000`.

```json
{
  "surface_materials": {
    "cotton": {
      "youngs_modulus_pa": 100000,
      "poissons_ratio": 0.3,
      "dynamic_friction": 0.6,
      "thickness_m": 0.001,
      "bending_rigidity_n_m": 0.00001
    }
  },
  "surface_bodies": {
    "/Scene/Cloth/ClothMesh": {
      "material": "cotton",
      "mass_kg": 0.0225,
      "contact_offset_m": 0.002,
      "rest_offset_m": 0.0005,
      "position_iterations": 32,
      "self_collision": true,
      "speculative_ccd": true,
      "collision_pair_update_frequency": 4,
      "collision_iteration_multiplier": 4,
      "render_surface": {
        "thickness_m": 0.001,
        "smooth": true
      }
    }
  }
}
```

This excerpt is a starting point for a 30 cm square diagnostic sheet, not a
complete physics file or a measured textile specification. Scale mass from area
and the intended fabric weight; do not copy it into a full bedsheet. The saved
authoring report includes the resolved native coefficient and effective rigidity.

## Appearance

With `render_surface` present, the adapter keeps the original triangle geometry
as `SimulationMesh`, adds a render-only shell, and binds it through native
deformable skinning. The original body path still identifies the native body and
saved state. The shell introduces no grasp attachment or frame-by-frame point
rewrite. Without the field, the adapter simulates and renders the single original
mesh.

The shell preserves boundary holes and material/UV regions. It does not invent
sewn hems, pile geometry or garment parts. Model visible seams or reinforced tabs
when they matter to the input, and keep the physical surface connected.

Author Principled materials in Blender. The shared `appearance_blender` helper
available to authoring scripts supports an optional packed textile normal map:

```python
from appearance_blender import fabric_detail

fabric_detail(
    material,
    style="plain_weave",       # also canvas or terry
    repeats=(96, 96),          # repeats over the existing UV square
    strength=0.25,
    resolution=1024,
)
```

Base color, task labels and existing UVs are retained. Normal detail is shading,
not yarn geometry. Choose texture scale from the reference and check the actual
Isaac camera output. `image_material` also accepts an explicit `normal_texture`
and `normal_strength` alongside color and roughness textures.

## Grasp attachment

Robots grasp cloth through native contact and friction. Declare the optional
boolean `grasp_attachment: true` on a surface body only where a measured friction
pinch cannot hold the task's static load or the pulls its rules expect. In the
task runtime (Task Setting checks and evaluation), once a closed R1 Pro or ARX X5
jaw has settled on the sheet with both fingers, the platform attaches the nodes
between the fingers to the finger link until the jaw's command opens, and removes
the attachment before every reset. The hold has no slip limit. One surface body
per scene may declare it.

## Construction and short checks

1. Retain required counts, holes, seams, layers and initial state in Blender.
   Use reasonably uniform triangles; add local resolution around thin loops and
   eyelets when their shape needs it. Do not uniformly multiply all scene meshes.
2. Select material values with explicit units. Increase resistance to bending
   only when the intended fabric requires it; cloth must still drape and fold.
3. Configure with `studio_configure_surface` or `studio_configure_contact`.
4. Independently reload/reset, inspect a short native run and a close view.
   Check render deformation, open holes, required initial holding and finite state.
5. Run a targeted release/contact check if an affected mechanism needs evidence.

Textile construction requires at least **3 simulation seconds per reset and
replay episode**. Compute this as `steps * dt`: 300 steps at `dt=0.001` are only
0.3 seconds. A 3-second run needs 3,000 steps at that timestep, or 720 steps at
`dt=1/240`. This is an engineering observation minimum, not an official material
default, a requirement to stop moving, or proof that three seconds are sufficient
for every mechanism. Extend the observation when the state is still ambiguous.

The independent appearance review automatically receives the evolved views from
both episodes, with their actual elapsed simulation time. Inspect these alongside
the initial image. If an uncommanded run loses required support/hardware, drives
cloth through a support, or produces large spontaneous crumpling, investigate
initial interpenetration, triangle quality, contact margins and material scales
before cosmetic refinement. Report what was observed and what remains unverified;
do not hide a failing evolved state behind an attractive initial render.

Natural folds are acceptable. Tiny velocity fluctuations, all-node stillness,
perfectly flat fabric and complete robot success are not default build gates.
Keep a bounded repair budget and report which interactions were actually tested.
Changing these settings creates a new task version; evaluation results stay with
the task version, assets and parameters they ran with.
