from collections.abc import Sequence
import os
import runpy
from typing import List

from isaacsim.core.prims import SingleGeometryPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.prims import is_prim_path_valid
from isaacsim.core.utils.stage import get_current_stage
from isaacsim.core.utils.string import find_unique_string_name
from isaacsim.sensors.camera import Camera
import numpy as np
from numpy import ndarray
from omegaconf import DictConfig, OmegaConf
import torch

from embodied_studio.simulation.environment.isaac_rl_env import IsaacRLEnv
from embodied_studio.simulation.environment.paths import ENV_CONFIG_PATH
from embodied_studio.simulation.environment.seeding import env_seed_list, seed_env
from embodied_studio.simulation.geometry.collision_world import pose_matrix
from embodied_studio.simulation.geometry.rotations import euler_angles_to_quat

# The task package's camera template. It is run, not imported, because some templates edit their
# dicts after defining them.
_TEMPLATES = runpy.run_path(os.path.join(ENV_CONFIG_PATH, "camera", "template.py"))
REAL_MAP = {
    "Gemini_345Lg": _TEMPLATES["GEMINI_345LG"],
    "third_view": _TEMPLATES["THIRD_VIEW"],
    "d435": _TEMPLATES["D435"],
}

VISUAL_MAP = {"pinhole": _TEMPLATES["PINHOLE"]}


class CameraManager:
    """
    This manager is responsible for managing all cameras in the environment.
    It handles camera creation, configuration, and management of camera-related operations.
    """

    def __init__(
        self,
        num_envs: int,
        camera_config: DictConfig,
        device: torch.device,
        seeds_per_env: Sequence[int] | None = None,
    ):
        """
        Initialize the CameraManager with the number of environments, camera configuration and device.
        """
        self.num_envs = num_envs
        self.camera_config = camera_config
        self.init_config = camera_config
        self.device = device
        self.sim: IsaacRLEnv = None
        self.cameras: List[List[Camera]] = []  # List of cameras for all environments
        self.cameras_xform_path: List[List[str]] = []  # List of camera xforms path
        self.cameras_xform: List[List[SingleGeometryPrim]] = []  # List of camera xforms
        self.camera_names: List[List[str]] = []  # List of camera names
        self.camera_poses: List[List[ndarray]] = []
        self.optical_local = []
        self.last_native_sync = []
        # Set by the authoring qualification run, which records every verified mounted-camera pose.
        self.qualification_history = None
        self.qualification_phase = None
        self.update_env_seeds(seeds_per_env)

    def update_env_seeds(self, seeds: Sequence[int] | None):
        """Update the per-environment seeds that camera setup reseeds with."""
        self._seeds_per_env = env_seed_list(seeds, self.num_envs)

    def _camera_handles_valid(self) -> bool:
        """Check whether cached camera prim handles are still valid on the stage."""
        if not self.cameras_xform or len(self.cameras_xform) != self.num_envs:
            return False
        for env_xforms in self.cameras_xform:
            for camera_xform in env_xforms:
                try:
                    prim = camera_xform.prim
                    if prim is None or not prim.IsValid():
                        return False
                except Exception:
                    return False
        return True

    def _remove_camera_prims(self):
        """Remove existing camera prims when rebuilding after a hard scene reset."""
        stage = get_current_stage()
        for env_paths in self.cameras_xform_path:
            for prim_path in env_paths:
                if is_prim_path_valid(prim_path):
                    try:
                        stage.RemovePrim(prim_path)
                    except Exception:
                        pass

    def destroy(self):
        self._remove_camera_prims()
        self.cameras = []
        self.cameras_xform_path = []
        self.cameras_xform = []
        self.camera_names = []
        self.camera_poses = []

    def initialize(self, sim: IsaacRLEnv):
        """
        Create the cameras, then reseed with the first environment's seed.
        Called from _post_setup_scene before the capture manager initializes.
        """
        self.create_cameras()
        self.sim = sim
        seed_env(self._seeds_per_env, 0)

    def post_init(self):
        """
        Initialize the camera xforms on the physics view.
        Called from _post_setup_scene after the cameras exist, and by reset.
        """
        physics_sim_view = SimulationManager.get_physics_sim_view()
        for env_id in range(self.num_envs):
            for camera_xform in self.cameras_xform[env_id]:
                camera_xform.initialize(physics_sim_view)

    def create_cameras(self):
        """
        Create cameras based on the configuration. We create camera prims here and set camera parameters here.
        We do not set camera pose here, which is handled by init_camera_pose.
        Render products are created by TiledCaptureManager.init_cameras.
        Called by initialize, and by reset when the camera prims were lost.
        """
        for env_id in range(self.num_envs):
            env_name = f"/World/envs/env_{env_id}"
            self.cameras.append([])
            self.cameras_xform_path.append([])
            self.cameras_xform.append([])
            self.camera_names.append([])
            cam_id = 0
            config = OmegaConf.to_container(self.init_config, resolve=True)
            default_frequency = config.pop("default_frequency", None)
            if "annotator" in config:
                config.pop("annotator")
            if "random" in config:
                raise ValueError("Camera pose randomization is not supported")

            self.camera_config = OmegaConf.create(config)
            for camera_name, camera_config in self.camera_config.items():
                self.camera_names[env_id].append(camera_name)
                if camera_config.camera.get("mount_link") is not None:
                    # PhysX/Fabric updates a body's transform without updating
                    # the authored USD transform. A world-pose setter below
                    # that body therefore writes a local pose against the wrong
                    # parent. Keep owned render cameras under a stable parent;
                    # mounted_cameras composes the unchanged optical calibration
                    # from the live native body exactly once before rendering.
                    cur_camera_xform_path = find_unique_string_name(
                        env_name + "/PolicyCameras/" + f"Camera_{cam_id}",
                        is_unique_fn=lambda x: not is_prim_path_valid(x),
                    )
                else:
                    cur_camera_xform_path = find_unique_string_name(
                        env_name + f"/Camera_{cam_id}",
                        is_unique_fn=lambda x: not is_prim_path_valid(x),
                    )
                self.cameras_xform_path[env_id].append(cur_camera_xform_path)

                if camera_config.camera.get("source_camera") is not None:
                    # Reuse the robot asset's intrinsics and local optical pose
                    # on a new owned camera prim. Cleanup never removes the
                    # source camera or a robot link.
                    stage = get_current_stage()
                    source_path = env_name + "/" + camera_config.camera.source_camera
                    source = stage.GetPrimAtPath(source_path)
                    if not source or source.GetTypeName() != "Camera":
                        raise ValueError(f"Robot asset camera is absent: {source_path}")
                    stage.DefinePrim(cur_camera_xform_path, "Xform")
                    cur_camera_xform = SingleGeometryPrim(
                        prim_path=cur_camera_xform_path,
                        name=camera_name,
                        collision=False,
                    )
                    self.cameras_xform[env_id].append(cur_camera_xform)
                    cur_camera_path = cur_camera_xform_path + "/" + camera_name
                    stage.DefinePrim(cur_camera_path, "Camera").GetReferences().AddInternalReference(source.GetPath())
                    cur_camera = Camera(
                        prim_path=cur_camera_path,
                        resolution=tuple(camera_config.camera.get("resolution", [640, 480])),
                        frequency=default_frequency,
                    )
                    self.cameras[env_id].append(cur_camera)
                    cam_id += 1
                    continue

                # Args
                args_info = REAL_MAP.get(camera_config.camera.type, None)
                if args_info is None:
                    raise ValueError(f"Camera type {camera_config.camera.type} not found in template map.")

                visual_args_info = VISUAL_MAP.get(camera_config.camera.mesh)
                if visual_args_info is None:
                    raise ValueError(
                        f"Camera mesh {camera_config.camera.mesh} specified for "
                        f"camera type {camera_config.camera.type} not found in visual template map."
                    )
                get_current_stage().DefinePrim(cur_camera_xform_path, "Xform")
                cur_camera_xform = SingleGeometryPrim(
                    prim_path=cur_camera_xform_path,
                    name=find_unique_string_name(
                        camera_name,
                        is_unique_fn=lambda x: not is_prim_path_valid(x),
                    ),
                    collision=False,
                )
                self.cameras_xform[env_id].append(cur_camera_xform)
                cur_camera_path = cur_camera_xform_path + f"/{camera_name}"
                cur_camera_resolution = args_info["resolution"]
                cur_camera = Camera(
                    prim_path=cur_camera_path,
                    resolution=cur_camera_resolution,
                    frequency=default_frequency,
                )
                cur_camera.set_lens_distortion_model("pinhole")
                cur_camera.set_local_pose(
                    visual_args_info["position"],
                    visual_args_info["orientation"],
                    "usd",
                )
                if args_info.get("focal_length") is not None:
                    cur_camera.set_focal_length(args_info["focal_length"])
                if args_info.get("horizontal_aperture") is not None:
                    cur_camera.set_horizontal_aperture(args_info["horizontal_aperture"], False)
                if args_info.get("vertical_aperture") is not None:
                    cur_camera.set_vertical_aperture(args_info["vertical_aperture"], False)
                if args_info.get("clipping_range") is not None:
                    cur_camera.set_clipping_range(
                        near_distance=args_info["clipping_range"][0],
                        far_distance=args_info["clipping_range"][1],
                    )
                self.cameras[env_id].append(cur_camera)

                cam_id += 1
        # Retain immutable optical calibration before live world-pose updates.
        # PhysX/Fabric does not keep the authored USD link transforms current.
        from pxr import UsdGeom

        cache = UsdGeom.XformCache()
        stage = get_current_stage()
        self.optical_local = [
            [
                np.asarray(
                    cache.GetLocalToWorldTransform(stage.GetPrimAtPath(camera.prim_path))
                    * cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent)).GetInverse()
                ).T.copy()
                for camera, parent in zip(row, parents)
            ]
            for row, parents in zip(self.cameras, self.cameras_xform_path)
        ]
        return

    def init_camera_pose(self):
        """
        Set every camera to its configured pose, reseeding with each environment's seed first.
        Called by reset.
        """
        if not self.camera_poses or len(self.camera_poses) != self.num_envs:
            self.camera_poses = [[] for _ in range(self.num_envs)]

        for env_id in range(self.num_envs):
            seed_env(self._seeds_per_env, env_id)
            self.camera_poses[env_id] = []
            cam_id = 0
            for camera_config in self.camera_config.values():
                cur_camera_xform = self.cameras_xform[env_id][cam_id]
                # "+ 0.0" promotes int lists to float32 and turns -0.0 into +0.0.
                if hasattr(camera_config.camera, "ori") and camera_config.camera.ori is not None:
                    if torch.tensor(camera_config.camera.ori).shape[0] == 3:
                        orientation = euler_angles_to_quat(
                            torch.tensor(camera_config.camera.ori) + 0.0,
                            degrees=True,
                        )
                    else:
                        orientation = torch.tensor(camera_config.camera.ori)
                else:
                    orientation = euler_angles_to_quat(torch.tensor([0, 0, 0]))
                if hasattr(camera_config.camera, "pos") and camera_config.camera.pos is not None:
                    position = torch.tensor(camera_config.camera.pos)
                else:
                    position = torch.tensor([0, 0, 1])
                final_position = position + 0.0
                cur_camera_xform.set_local_pose(
                    final_position,
                    orientation,
                )
                from transforms3d.quaternions import mat2quat

                optical = self.optical_local[env_id][cam_id]
                self.cameras[env_id][cam_id].set_local_pose(
                    torch.tensor(optical[:3, 3], device=self.device, dtype=torch.float32),
                    torch.tensor(mat2quat(optical[:3, :3]), device=self.device, dtype=torch.float32),
                    camera_axes="usd",
                )
                self.camera_poses[env_id].append(cur_camera_xform.get_local_pose())
                cam_id += 1

        return

    def reset(self):
        """
        Restore every camera's configured pose at an environment reset, without advancing physics.
        If a hard scene reset removed the camera prims, the cameras are created again first.
        """
        # If the scene was hard-reset, previous prim handles may be invalid
        if not self._camera_handles_valid():
            self.destroy()
            self.create_cameras()

        # Implementation for resetting camera configurations
        self.post_init()
        self.init_camera_pose()
        self.sim.sim.forward()

    def get_camera_intrinsics(self, cam_id: int, env_id: int = 0) -> np.ndarray:
        """
        Return 3x3 intrinsic matrix K for the given camera, computed from config params.
        """
        camera_name = self.camera_names[env_id][cam_id]
        camera_cfg = self.camera_config[camera_name].camera
        if camera_cfg.get("source_camera") is not None:
            raise ValueError(f"Camera {camera_name} reuses a robot asset camera, which has no template intrinsics")
        args_info = REAL_MAP[camera_cfg.type]
        width, height = args_info["resolution"]
        fx = (width * args_info["focal_length"]) / args_info["horizontal_aperture"]
        cx, cy = width / 2.0, height / 2.0
        return np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]], dtype=np.float64)

    def get_camera_extrinsics(self, cam_id: int, env_id: int) -> np.ndarray:
        """
        Return 4x4 camera-to-world matrix for the given camera (world frame).
        Uses get_world_pose so mounted (wrist) cameras are correctly handled.
        Quaternion convention: (w, x, y, z).
        """
        pos, quat = self.cameras[env_id][cam_id].get_world_pose(camera_axes="usd")
        return pose_matrix(np.concatenate([pos.cpu().numpy(), quat.cpu().numpy()]))
