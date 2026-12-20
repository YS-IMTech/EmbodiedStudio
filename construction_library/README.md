# Shared Construction Library

This folder holds the shared construction library: object knowledge, construction methods, example source code and example configurations for five physics types and ten interaction types. Entries are listed in `index.json`, which also records the library version.

```text
construction_library/
├── README.md        # How to use the library
├── index.json       # Entry index and library version
├── classification/  # Physics types and interaction capabilities
├── foundation/      # Basic build workflow and check references
├── guides/          # Guides the authoring agent reads when needed
├── objects/         # Object structure knowledge
└── recipes/         # Methods, source code and configurations by component
```

`evidence/author-…-library` in a workspace is an independent snapshot copied when a build starts. Continuing the build reads that snapshot and checks its library version, so do not replace or delete it. Existing run records do not count as new validation for the current task.

An entry's version number tracks that entry's own revisions.

The authoring agent first analyses the objects, their functional parts and their relations, then looks up methods by behaviour, structural conditions and interaction requirements. Object names help the search but do not set physical parameters directly. Geometry, materials and layout still come from the current input; the example shapes in the library do not limit new tasks.

The methods cover rigid bodies and joints, sheet-like soft bodies, slender flexible bodies, volumetric soft bodies and PBD liquids, with the matching contact, motion, containment, deformation and reset measurements. Each entry states where it applies and its known limits; the examples do not mean that every material or combined interaction has been validated.

The default build checks are the main appearance, a real physics configuration, the initial state of a short run, state readout, and an independent save and reload. A complete successful robot operation, parameter sweeps and precision thresholds unrelated to the requirements are not default gates. The task goal, mechanisms and formal scoring must still be implemented in full.

Start from [index.json](index.json). Examples, configurations and sources are in `recipes/`, `foundation/` and `classification/`; the [recipes component index](recipes/README.md) keeps each component's description, source code, configuration and checks in one folder. A new object must use its own real geometry, resource paths and the run evidence it needs.
