"""Current-solve CPU tensor contact readback for declared fixed-task sensors.

GPU dynamics/rendering remain enabled. Settings must be established before the
native context is constructed and restored before physics initialization;
changing tensor device after CUDA buffers exist is unsafe.
"""

from embodied_studio.simulation.state.native_contact_reports import REPORT_PROCESSING_FLAG, TENSOR_DEVICE_FLAG

FLAGS = (REPORT_PROCESSING_FLAG, TENSOR_DEVICE_FLAG)


def enable_contact_readback():
    import carb

    settings = carb.settings.get_settings()
    for key in FLAGS:
        settings.set_bool(key, False)
    if any(settings.get(key) is not False for key in FLAGS):
        raise RuntimeError("Native contact processing/readback could not be enabled")


def prepare_contact_config(config):
    """Call on the private config copy before TaskEnv creates any managers."""
    config.sim.device = "cpu"
    config.sim.use_fabric = True
    enable_contact_readback()


def configure_contact_sensor(prim):
    """Disable sleeping only on an explicitly declared sensor, before init."""
    from pxr import PhysxSchema

    api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    previous = api.GetSleepThresholdAttr().Get()
    api.CreateSleepThresholdAttr(0.0)
    if api.GetSleepThresholdAttr().Get() != 0.0:
        raise RuntimeError(f"Contact sensor sleep threshold was not installed: {prim.GetPath()}")
    return {"sensor": str(prim.GetPath()), "previous_sleep_threshold": previous, "sleep_threshold": 0.0}


def verify_contact_readback():
    """Reject a disabled current-solve channel, never substitute cached force."""
    import carb
    from omni.physx import get_physx_interface

    settings = carb.settings.get_settings()
    native = get_physx_interface()
    if any(settings.get(key) is not False for key in FLAGS):
        raise RuntimeError("Native contact processing/readback was disabled")
    if not native.is_running() or native.is_readback_suppressed():
        raise RuntimeError("Native contacts require running unsuppressed readback")
    if native.get_overwrite_gpu_setting() != 1:
        raise RuntimeError("Declared contact readback must retain GPU dynamics")
    return {"contact_processing_disabled": False, "readback_suppressed": False, "gpu_dynamics_override": 1}


def verify_contact_sensors(stage, sensors):
    from pxr import PhysxSchema

    result = verify_contact_readback()
    result["sensors"] = {}
    for path in sensors:
        prim = stage.GetPrimAtPath(path)
        if not prim or PhysxSchema.PhysxRigidBodyAPI(prim).GetSleepThresholdAttr().Get() != 0.0:
            raise RuntimeError(f"Declared contact sensor sleep threshold changed at reset: {path}")
        if PhysxSchema.PhysxContactReportAPI(prim).GetThresholdAttr().Get() != 0.0:
            raise RuntimeError(f"Declared contact sensor reporting threshold changed at reset: {path}")
        result["sensors"][path] = {"sleep_threshold": 0.0, "report_threshold": 0.0}
    return result
