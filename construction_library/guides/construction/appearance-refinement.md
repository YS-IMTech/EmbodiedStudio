# Optional reference-guided appearance refinement

A required robot-layout review during Task Setting preserves the scene's
completed optional reviews. It refreshes the layout evidence and independent
Critic, then returns to Task Setting; it does not start another refinement cycle.

GUI, HTTP and Python build submissions take these settings as
`appearance_refinement`; the CLI sets `rounds` and early finish. This example
shows the defaults with two focus items:

```yaml
appearance_refinement:
  rounds: 3
  allow_early_finish: true
  focus:
    - Main object silhouette and visible openings
    - Reference material, color and texture scale
  max_seconds: 600
```

`rounds` defaults to three and accepts 0–5. Zero disables extra refinement.
`allow_early_finish` defaults to true: after a concrete reference/current-image comparison finds no useful optional edit, the author may finish early with the remaining differences recorded. An explicit false requires all requested rounds. The same Agent completes each requested
review in a separate host-scheduled turn, within the time budget. It compares
reference and native views and either keeps a checked improvement, reverts an
unsuccessful attempt, or records an unchanged review with a concrete comparison.
An unchanged review does not count as a modification. Enabling early finish
allows the Agent to stop before completing all rounds, with a recorded reason;
an early exit does not increment the completed-review counter.

`max_seconds` is a total optional-work
budget, checked between model turns and decisions; an in-progress atomic build or
native check can finish after it. It excludes the initial required construction.
Required defects cannot be waived by setting zero rounds or exhausting a budget.

1. Read the actual reference and task requirements; distinguish visible facts
   from allowed adaptations. Preserve both the main appearance and required
   interactions in the first candidate.
2. Complete the required native checks and the read-only main-appearance Critic.
3. When optional rounds are enabled, the host checkpoints editable sources and
   the checked candidate. It continues the **same** construction conversation.
4. Record a short discrepancy list. Use the same camera, lighting and object crop
   for before/after inspection. Change selected objects, not the whole scene.
5. Submit the changed candidate through the normal native checks and Critic.
   `studio_appearance_decision` then keeps the improvement or restores the last
   checked version. Failed editable attempts remain retained for diagnosis.
6. The final selection requires ordinary user review and fixed-task saving.
   Policy scores from before the change do not describe the changed images.

GUI: **Build / Edit → Independent Critics → Appearance refinement → Customize for this build**.
For a retained scene, the disabled fields display that run's effective settings.
Enable customization to change rounds (0–5), early finish, time budget and focus,
then submit **Apply change** or an object-property edit. Without customization,
a new scene edit inherits the selected run's settings. A package submission uses
the default settings unless explicitly overridden.

Every new scene edit starts its own optional-review cycle after required checks.
Previous requests, packages, round histories and saved task versions remain
unchanged. Answering a pending question or an internal Task Setting/layout
continuation preserves the in-progress settings and budget. The UI explains why
settings are locked during a run or while a question is pending.

HTTP/Python callers submit `task_selection: null` with the retained `resume` ID
to start a new scene edit, and may supply `appearance_refinement`. Omitting it
inherits the resumed run's settings. Direct `author_scene` callers use
`new_scene_edit=True`. Overrides during an ordinary resume are rejected.

The run summary shows completed reviews, modified/adopted candidates and the
ending status. Expand **Build evidence → Extra review rounds → Round decisions**
for the comparisons. **Builds** counts Blender exports, not review rounds;
completed review records remain visible when the same run enters Task Setting.

CLI overrides preserve the original input and retain the effective input separately:

```bash
embodied-studio task build --source /path/to/task \
  --state /path/to/studio --profiles /path/to/profiles.json \
  --project PROJECT_ID --appearance-rounds 3 --no-allow-early-finish
```

Without these flags the imported request keeps its defaults: three rounds, early
finish allowed. Python and HTTP callers can supply
`appearance_refinement={"rounds": 3, "allow_early_finish": True}` to the same
`queue_package` operation. Missing fields use the documented defaults.

Records distinguish `review_rounds_completed`, `modified_rounds` and
`accepted_candidates`. `end_reason` is `rounds_completed`, `early_finish`,
`time_budget_exhausted` or `disabled`. Exhausting time can return the last checked
candidate with fewer completed reviews; it never claims all requested rounds
completed or waives required construction checks.

A saved request keeps its refinement settings. Imports default to three rounds
with early finish allowed. A resumed conversation keeps its registered tool
schemas, and a resumed run keeps its recorded review and modification counts.

There is no object-name or material-recipe whitelist. The author can create new
Blender geometry, procedural shaders, image textures, UVs and baking code.
Shared methods supply reusable knowledge and tools, not predefined appearances.

Material-only changes should preserve all physical content. Changing mesh points,
topology, transforms, contacts, openings, joints or deformable structure requires
affected native checks; a small bounding-box difference is not proof of safety.
Do not paint over a hole to claim corrected geometry. Changing task meaning,
confirmed scoring, a required interaction or the simulation approach needs a user
decision. Correcting part positions or proportions that the user did not fix,
while preserving required behavior, does not itself require approval.

Appearance comparisons are author judgments with retained image evidence, not
objective similarity scores. Required physical evidence remains bound to its
candidate; this feature does not relabel results of an earlier candidate for a
new asset.

For a procedural Base Color that USD cannot preserve, author real UVs and opt in
to selected-object color baking in the Blender script:

```python
import json
scene["embodied_appearance_export"] = json.dumps({
    "objects": ["SelectedObject"], "resolution": 512,
})
```

The worker bakes unlit color only, without scene shadows or highlights, clones
shared materials per object, retains image assets and records the bake time.
It does not claim to bake roughness or normals. Inspect the resulting native
USD material response; author portable image maps for other channels as needed.
The worker is snapshotted with the build, so later tool changes do not rewrite
earlier evidence.

The optional expert utility
`embodied_studio.authoring.construction.appearance.appearance_usd.apply_material_export(configured, exported, output)`
copies shading and UVs from an unchanged Blender export onto a new copy of a
configured native scene. It rejects changed mesh membership, points, topology or
transforms. Visual materials stay under the default scene prim, and material face
groups are matched by their exact face partition even when Blender renames them.
It checks default-prim reference composition and records physical-content equality.

Run the utility in a USD-capable environment. It is an asset refinement utility,
not a shortcut through `studio_finish_construction`: the normal authoring flow
requires its candidate-specific checks. It never changes task scores, rewrites
recorded observations or makes a new native/policy-success claim. Native views
and independent loading must be inspected. Instanced geometry is conservatively
rejected.
