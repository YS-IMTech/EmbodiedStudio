"""Native rigid contact reports alongside GPU deformable tensors.

The installed CPU tensor backend cannot read deformable element indices.
This adapter leaves FrozenPhysicsScene's native GPU capture/reset intact and
reads rigid impulses through PhysX's independent contact-report interface.
It does not emulate tensor topology, write physical state, or invent forces.
"""

from copy import deepcopy

import numpy as np


class StateDataError(ValueError):
    """An exact native contact frame cannot be decoded or reused safely."""


def finite(value, shape):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise StateDataError("Invalid native contact vector")
    return result


BACKEND = "physx_contact_reports_with_gpu_tensors"
REPORT_PROCESSING_FLAG = "/physics/disableContactProcessing"
TENSOR_DEVICE_FLAG = "/physics/suppressReadback"


def _report_interfaces():
    import carb
    from isaacsim.core.simulation_manager import SimulationManager
    from omni.physx import get_physx_interface

    return carb.settings.get_settings(), SimulationManager, get_physx_interface()


def verify_gpu_report_pipeline(device, *, running=True):
    """Validate the report channel without applying the CPU tensor contract.

    In this installed native runtime suppressReadback selects the tensor device.
    It must stay true for GPU surface topology and GPU robot reset buffers.
    PhysX contact reports have their own disableContactProcessing switch.
    """
    settings, manager, native = _report_interfaces()
    if not isinstance(device, str) or not device.startswith("cuda:"):
        raise StateDataError("Mixed contact readback requires an explicit CUDA tensor device")
    if settings.get(REPORT_PROCESSING_FLAG) is not False:
        raise StateDataError("Native contact report processing is disabled")
    if settings.get(TENSOR_DEVICE_FLAG) is not True:
        raise StateDataError("GPU tensor readback mode changed to CPU")
    actual = manager.get_physics_sim_device()
    if actual != device:
        raise StateDataError(f"Native tensor device {actual} differs from configured {device}")
    if native.get_overwrite_gpu_setting() != 1:
        raise StateDataError("Native contact reports require the configured GPU dynamics")
    if running and (not native.is_running() or not native.is_readback_suppressed()):
        raise StateDataError("Native GPU report channel is not running in the configured tensor mode")
    return {
        "contact_processing_disabled": False,
        "tensor_readback_suppressed": True,
        "tensor_device": actual,
        "gpu_dynamics_override": 1,
        "contact_report_transport": "PhysX immediate contact reports",
    }


def configure_gpu_report_pipeline(device):
    """Finalize native settings BEFORE asset buffers/views are initialized.

    TaskContacts supplies exact sensor bindings but also selects CPU readback.
    Restore the saved device through the native public API before PLAY, rather
    than converting already-created robot buffers or bypassing their reset.
    """
    settings, manager, native = _report_interfaces()
    if native.is_running():
        raise StateDataError("Cannot change tensor device after physics initialization")
    if not isinstance(device, str) or not device.startswith("cuda:"):
        raise StateDataError("Mixed contact readback requires an explicit CUDA tensor device")
    manager.set_physics_sim_device(device)
    settings.set_bool(REPORT_PROCESSING_FLAG, False)
    return verify_gpu_report_pipeline(device, running=False)


def empty_groups(pairs, *, status, step):
    return {
        name: {
            "forces_n": {alias: [0.0, 0.0, 0.0] for alias in spec["aliases"]},
            "sum_magnitudes_n": 0.0,
            "sample_status": status,
            "native_step_index": step,
            "backend": BACKEND,
        }
        for name, spec in pairs.items()
    }


def normal_forces(pairs, headers, data, *, dt, step, stage_id, decode_path, lost_type):
    """Aggregate the normal part of actual per-step impulses, in world newtons.

    ContactData.impulse is the impulse on actor0; actor1 receives its negative.
    Actor identities select dynamic bodies. Collider identities select exact
    static shapes, retaining the platform's converted-floor aliases.
    """
    if not np.isfinite(dt) or dt <= 0:
        raise StateDataError("Contact impulses require positive finite physics dt")
    forces = {name: {alias: np.zeros(3) for alias in spec["aliases"]} for name, spec in pairs.items()}
    points = 0
    for header in headers:
        if int(header.stage_id) != stage_id:
            raise StateDataError("Contact report belongs to a different native stage")
        start, count = int(header.contact_data_offset), int(header.num_contact_data)
        if count < 0 or (count and (start < 0 or start + count > len(data))):
            raise StateDataError("Native contact report has invalid point ranges")
        if header.type == lost_type:
            if count:
                raise StateDataError("Lost contact unexpectedly retains solver impulses")
            continue
        actor = [decode_path(header.actor0), decode_path(header.actor1)]
        collider = [decode_path(header.collider0), decode_path(header.collider1)]
        impulse = np.zeros(3)
        for index in range(start, start + count):
            contact = data[index]
            normal = finite(contact.normal, (3,))
            length = np.linalg.norm(normal)
            if not np.isclose(length, 1.0, atol=1e-4, rtol=0):
                raise StateDataError("Native contact normal is not unit length")
            vector = finite(contact.impulse, (3,))
            finite(contact.position, (3,))
            if not np.isfinite(contact.separation):
                raise StateDataError("Native contact separation is invalid")
            impulse += normal * np.dot(vector, normal)
            points += 1
        for name, spec in pairs.items():
            if spec["sensor"] not in actor:
                continue
            sensor_index = actor.index(spec["sensor"])
            other = 1 - sensor_index
            # Prefer an explicitly requested rigid body to its child collider.
            target = (
                actor[other]
                if actor[other] in spec["targets"]
                else collider[other]
                if collider[other] in spec["targets"]
                else None
            )
            if target is not None:
                alias = spec["aliases"][spec["targets"].index(target)]
                forces[name][alias] += (1.0 if sensor_index == 0 else -1.0) * impulse / dt
    result = empty_groups(pairs, status="current_native_solve", step=step)
    for name, values in forces.items():
        result[name]["forces_n"] = {path: force.tolist() for path, force in values.items()}
        result[name]["sum_magnitudes_n"] = float(sum(np.linalg.norm(v) for v in values.values()))
    return result, {"native_step_index": step, "header_count": len(headers), "contact_point_count": points, "dt_s": dt}


class ReportFrames:
    """One fresh contact frame per physics step; a missing or stale frame is an error."""

    def __init__(self, pairs):
        self.pairs = deepcopy(pairs)
        self.step = None
        self.values = None

    def reset(self, step):
        self.step = int(step)
        # Reset/observation cannot run a new physics solve. Do not reuse the
        # previous episode's last contact buffer as initial-state evidence.
        self.values = empty_groups(self.pairs, status="no_post_reset_solve", step=self.step)

    def capture(self, step, headers, data, **kwargs):
        step = int(step)
        if self.step is None or step != self.step + 1:
            raise StateDataError("Contact reports require one fresh frame per physics step")
        # Failed decoding never publishes a fabricated zero-force frame.
        values, _ = normal_forces(self.pairs, headers, data, step=step, **kwargs)
        self.values, self.step = values, step

    def sample(self, step):
        if self.step is None or int(step) != self.step:
            raise StateDataError("Contact report is missing or stale for this physics step")
        return deepcopy(self.values)


class NativeContactReports:
    def __init__(self, stage, groups, *, root, device):
        from omni.physx import get_physx_interface, get_physx_simulation_interface
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools, UsdUtils

        from embodied_studio.simulation.tasks.task_state import TaskContacts

        # Reuse the shared pre-init sensor setup, exact rigid-descendant filter
        # expansion, sleep settings and support aliases. Its CPU readback flag
        # is restored to the SAVED GPU device before PLAY initializes any asset
        # buffers/views. No CPU contact tensor views are created.
        if get_physx_interface().is_running():
            raise StateDataError("Contact sensor configuration must precede physics initialization")
        self.setup = TaskContacts(stage, groups, root=root)
        self.device = device
        pipeline = configure_gpu_report_pipeline(device)
        self.frames = ReportFrames(self.setup.pairs)
        self.stage = stage
        self.stage_id = int(UsdUtils.StageCache.Get().GetId(stage).ToLongInt())
        self.native = get_physx_simulation_interface()
        self.decode_path = lambda value: str(PhysicsSchemaTools.intToSdfPath(value))
        self.lost_type = ContactEventType.CONTACT_LOST
        self.metadata = {
            "backend": BACKEND,
            "force_units": "N",
            "source": "PhysX get_contact_report; normal impulse divided by physics dt",
            "tensor_topology_source": "unchanged FrozenPhysicsScene GPU deformable view",
            "pairs": deepcopy(self.setup.pairs),
            "cpu_tensor_views": False,
            "reset_contact_state": "no_post_reset_solve until first explicit physics step",
            "pre_initialization_pipeline": pipeline,
        }

    def reset(self, step, device):
        from pxr import PhysxSchema

        if str(device) != self.device:
            raise StateDataError("Mixed-physics contact adapter changed its configured tensor device")
        report = verify_gpu_report_pipeline(self.device)
        report["sensors"] = {}
        # Preserve the same zero report/sleep thresholds as the shared sensor
        # binding contract, without imposing its CPU tensor readback mode.
        for path in self.setup.sensor_setup:
            prim = self.stage.GetPrimAtPath(path)
            if not prim or PhysxSchema.PhysxRigidBodyAPI(prim).GetSleepThresholdAttr().Get() != 0.0:
                raise StateDataError(f"Declared contact sensor sleep threshold changed: {path}")
            if PhysxSchema.PhysxContactReportAPI(prim).GetThresholdAttr().Get() != 0.0:
                raise StateDataError(f"Declared contact sensor reporting threshold changed: {path}")
            report["sensors"][path] = {"sleep_threshold": 0.0, "report_threshold": 0.0}
        self.metadata["readback"] = report
        self.frames.reset(step)

    def capture(self, step, dt):
        verify_gpu_report_pipeline(self.device)
        headers, data = self.native.get_contact_report()
        self.frames.capture(
            step, headers, data, dt=dt, stage_id=self.stage_id, decode_path=self.decode_path, lost_type=self.lost_type
        )

    def sample(self, step):
        return self.frames.sample(step)
