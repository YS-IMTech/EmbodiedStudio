# Construction recipes

Use the catalog IDs in [../index.json](../index.json) to select a recipe. Directory names organize the files; they do not select physics, imply native qualification or change a saved task.

Each component keeps its descriptor, source examples, configuration and checks together. Descriptor `source_files` map each file name to a `path` from the catalog root; reading the entry returns the file text.

| Directory | Components |
| --- | --- |
| [actuated_liquid/](actuated_liquid/) | Joint-actuated liquid interaction |
| [continuous_cord/](continuous_cord/) | Continuous volume cord |
| [deformable_contact/](deformable_contact/) | Contact and settled-contact examples |
| [jointed_rigid/](jointed_rigid/) | Rigid bodies with joints |
| [liquid/](liquid/) | Particle liquid, regions and checks |
| [pin_connection/](pin_connection/) | Pin assembly and connection checks |
| [rigid_openings/](rigid_openings/) | Openings, geometry helpers and checks |
| [rigid_contact/](rigid_contact/) | Rigid payload contact and rotation measurement |
| [robot_payload/](robot_payload/) | Robot interaction with rigid and soft payloads |
| [robot_approach/](robot_approach/) | Robot approach plans and checks |
| [segmented_flexible/](segmented_flexible/) | Segmented strands and passage measurement |
| [surface_fabric/](surface_fabric/) | Surface meshes, textile appearance and fold correspondence |
| [volume_deformable/](volume_deformable/) | Volume meshes and compression |

Read each entry's declared scope and dependencies. Catalog reading verifies references; it does not execute recipes or establish task success. Keep source examples as examples, and derive new task geometry, settings and evidence from the actual input.
