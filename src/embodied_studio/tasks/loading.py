"""Load the explicitly selected, versioned Embodied Studio task package."""

from embodied_studio.tasks.core import active_task, load_fixed_task_class


def task_package():
    package = active_task()
    if package is None:
        raise ValueError("Select a saved Embodied Studio task package before starting simulation")
    return package


def load_task_class(task_name):
    return load_fixed_task_class(task_package(), task_name)


def task_config_path():
    # Class identity and manifest integrity are checked by the public evaluator.
    return task_package() / "task.yml"
