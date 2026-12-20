"""CuRobo lifetime compatibility for a mixed ARX / R1 Pro episode."""

from contextlib import contextmanager
from importlib import import_module


@contextmanager
def planner_runtime(presets):
    """Apply before creating planners and retain until their cleanup completes.

    With the pinned CuRobo runtime, an ARX graph replay can stall after an R1
    planner has been created and destroyed in the same process. Eager CUDA
    execution handles this mixed lifetime without changing solver settings.
    Other rosters retain their existing acceleration configuration.
    Evaluation processes are isolated; this is not a per-request thread toggle.
    """
    if set(presets) != {"arx_x5", "r1pro"}:
        yield {"policy": "existing_runtime"}
        return

    # The pinned public module re-exports boolean values, not live aliases.
    # Both namespaces are used by CuRobo and must agree before solver creation.
    modules = [import_module("curobo.runtime"), import_module("curobo._src.runtime")]
    previous = {id(module): (module, module.cuda_graphs) for module in modules}
    try:
        for module, _ in previous.values():
            module.cuda_graphs = False
        yield {
            "policy": "mixed_arx_r1pro_eager_cuda",
            "cuda_graphs": False,
            "reason": "Mixed planner lifetime compatibility",
        }
    finally:
        for module, value in previous.values():
            module.cuda_graphs = value
