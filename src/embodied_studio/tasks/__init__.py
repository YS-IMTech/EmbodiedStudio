"""Public saved-task operations; implementations live in the tasks domain."""

from .core import (
    active_task,
    catalog_tasks,
    content_hash,
    file_hash,
    inspect_task,
    inventory,
    load_fixed_task_class,
    materialize_assets,
    register_task,
    safe_path,
    save_task,
    validate_manifest,
)
