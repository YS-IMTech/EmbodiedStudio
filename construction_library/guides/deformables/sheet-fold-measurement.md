# Sheet fold correspondence

`SheetFoldCorrespondence` measures a common flat-sheet fold using persistent
material-point pairs. It does not infer folding from a smaller bounding box.
The reference pose has its X axis across the fold, Y axis along the crease and
Z axis normal to the initial sheet. Nodes on the negative-X side are paired
with reflected positive-X nodes. The initial triangular topology must have
consistent winding. The correspondence is fixed before motion.

The observer measures pair distance, opposing surface normals and signed layer
clearance. A translated sheet, a flat sheet compressed into a narrow strip,
coincident layers or incorrectly matched edges cannot satisfy these together.
The returned fraction and worst-pair witness make partial alignment visible.
Rigid transport of an already folded sheet preserves these measurements.

Use `kind: folded_layers` in a surface check or the surface portion of contact
checks. It reads the retained native `nodes.npz` and rechecks the initial/final
node bounds and centroid against the observation. Criteria contain:

| Field | Meaning |
|---|---|
| `reference_pose` | Initial crease frame: XYZ metres followed by WXYZ quaternion |
| `pair_tolerance_m` | Maximum reference reflection error |
| `crease_exclusion_m` | Exclude nodes immediately beside the bending crease |
| `minimum_pair_fraction` | Minimum fraction of all reference nodes included in unique pairs |
| `maximum_pair_distance_m` | Maximum current distance of a corresponding pair |
| `minimum_layer_gap_m` | Required clearance in the receiving side's normal direction |
| `maximum_normal_dot` | Upper bound for paired current normal dot products, between -1 and 0 |
| `minimum_aligned_fraction` | Fraction of pairs satisfying distance, normal and gap together |
| `layer_side` | +1 or -1 for the intended layer side |

These fields are internal measurement configuration, not required user task
input. The author derives them from the requested fold, sheet scale, mesh and
selected physical representation. There are no universal millimetre thresholds.
The chosen crease, number of folds and alignment fraction are provisional
method choices unless the original request specifies them. Do not turn this
method's symmetric reflection assumption into an extra task requirement.
In the construction plan, select only outcomes that distinguish the
requested fold from an actual unfolded, rolled or crumpled result. Retain other
fractions, worst-pair distances and local normal/gap deviations as diagnostics.
Inspect native images and persistent material points together when a numerical
failure may reflect a misplaced crease or harmless local wrinkles. Revise an
unsuitable method with retained evidence; do not repair a functioning scene just
to reach its first proposed fraction. Conversely, actual loss of required layers
during transfer remains a functional defect.
Native task code can initialize this observer once and call `sample` with each
actual sheet state to check retention during later operations. The final-state
construction check alone does not establish a legal action sequence.

The method covers sheets with sufficiently symmetric reference mesh coordinates
across a declared fold. It rejects insufficient pair coverage. Irregular garments,
nonmatching meshes and other fold structures need another explicit correspondence
method; nearest current positions must not silently replace material identity.
Normals and clearance do not certify triangle self-intersection, contact support,
grasping or basket occupancy. Those remain separate native measurements.

The measurement has analytic positive/negative controls and native-array
integrity checks. A complete folding task still requires its own retained
folding, transfer, withdrawal and support evidence; a method example does not establish it.
