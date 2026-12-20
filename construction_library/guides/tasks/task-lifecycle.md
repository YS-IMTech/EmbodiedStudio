# Saved task lifecycle

A draft is editable. A review binds the proposed task bytes, rules, construction sources and checks. Saving confirms that exact review and creates an independent fixed task version. Later editing never silently changes that saved version.

The documentation's Workflow pages cover creation, preview, review, save, export, editing and reevaluation. The lifecycle commands are `embodied-studio task build`, `continue`, `state`, `review`, `save`, `edit` and `export`.

`task continue --resume` continues a retained authoring run in the current draft. `task edit` derives a new draft from a saved task ID and version and checks the expected current draft identity. A new build then starts a fresh authoring conversation. A changed candidate requires a new review; confirmation cannot be transferred to another digest.

Full packages carry the saved runtime package, the editable build project and, unless a collection supplies them, its shared assets; only the runtime payload enters policy evaluation. Importing one creates an editable draft; it does not grant task acceptance or run native checks. Python callers use the shared `StudioService` and `TaskLifecycle` methods.
