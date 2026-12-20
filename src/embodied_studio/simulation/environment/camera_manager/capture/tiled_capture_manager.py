"""
Tiled capture manager: initializes tiled render products and annotators for eval.
"""

from copy import deepcopy
from typing import List

from isaacsim.sensors.camera import Camera
from omegaconf import DictConfig, OmegaConf
import warp as wp

from embodied_studio.simulation.environment.camera_manager.camera_manager import CameraManager
from embodied_studio.simulation.environment.camera_manager.capture.camera_view import CameraView, annotator_spec


class TiledCaptureManager:
    """
    Manages tiled camera capture: initializes cameras, render products, and annotators.
    """

    def __init__(
        self,
        num_envs: int,
        config: DictConfig,
        camera_manager: CameraManager,
    ):
        self.config = config
        self.camera_manager = camera_manager
        self.num_envs = num_envs
        self.annotator_type: List[List[List[str]]] = []
        self.cameras: List[List[Camera]] = camera_manager.cameras
        self.camera_names: List[List[str]] = camera_manager.camera_names
        self.tiled_cameras: List[CameraView] = []
        self.camera_prim_paths: List[List[str]] = []
        # Pre-allocated output buffers for each camera and annotator to reduce memory allocation
        # Format: {cam_id: {annotator_name: wp.array}}
        self._output_buffers: dict = {}
        self.camera_params = []

    def initialize(self, sim):
        """
        Initialize the capture manager.
        Called from _post_setup_scene after the cameras exist.
        """
        if len(self.cameras) == 0:
            self.cameras = self.camera_manager.cameras
            self.camera_names = self.camera_manager.camera_names

    def init_cameras(self):
        """
        Initialize cameras based on the configuration.
        1. Initialize the cameras
        2. Get all render_product control
        3. Attach Annotator
        """
        self.camera_prim_paths.clear()
        for env_id in range(self.num_envs):
            self.camera_prim_paths.append([])
            for camera in self.cameras[env_id]:
                self.camera_prim_paths[env_id].append(camera.prim_path)

        for _ in self.cameras[0]:
            self.annotator_type.append([])

        annotator_config = OmegaConf.to_container(self.config.annotator, resolve=True)
        if annotator_config is None:
            raise ValueError("The camera configuration has no annotator section")
        for cam_id, camera_name in enumerate(self.camera_names[0]):
            capture_config = annotator_config.get(camera_name, annotator_config.get("common"))
            if capture_config is None:
                raise ValueError(f"Camera {camera_name} has no annotator configuration and there is no common one")

            if capture_config.get("enabled", False):
                annotators = deepcopy(capture_config)
                annotators.pop("enabled")
                for annotator_name, annotator_setting in annotators.items():
                    if set(annotator_setting) != {"type"}:
                        raise ValueError(f"Annotator {annotator_name} of camera {camera_name} must set only its type")
                    self.annotator_type[cam_id].append(annotator_setting["type"])
            prim_paths_by_cam_id = [row[cam_id] for row in self.camera_prim_paths]

            camera_resolution = self.cameras[0][cam_id]._resolution
            height, width = camera_resolution[1], camera_resolution[0]
            tiled_camera = CameraView(
                prim_paths_by_cam_id,
                camera_resolution=[width, height],
                output_annotators=self.annotator_type[cam_id],
            )
            self.tiled_cameras.append(tiled_camera)
            # For a single environment this is the exact camera used by the
            # RGB render product, not an authored-transform getter.
            if self.num_envs == 1:
                import omni.replicator.core as rep

                self.camera_params.append(rep.annotators.get("CameraParams").attach(tiled_camera._render_product.path))

            # Pre-allocate output buffers for this camera's annotators
            self._output_buffers[cam_id] = {}

            for annotator_name in self.annotator_type[cam_id]:
                spec = annotator_spec(annotator_name)
                channels = spec["channels"]
                shape = (self.num_envs, height, width, channels)

                # Pre-allocate warp array on CUDA to reuse memory
                self._output_buffers[cam_id][annotator_name] = wp.zeros(shape, dtype=spec["dtype"], device="cuda:0")

    def step(self, env_ids: List[int] = None) -> list[dict]:
        """
        Step the annotators of every camera. When env_ids is given, use the given. Otherwise use all environments.
        Args:
            env_ids: List[int] - list of environment IDs to process
        Returns:
            data[cam_id][annotator_type] = [{"data": array, "info": dict} per env]
        """

        if env_ids is None:
            env_ids = list(range(self.num_envs))

        data = []
        for cam_id in range(len(self.cameras[0])):
            cam_data = {}
            annotator_names = self.annotator_type[cam_id]
            for annotator_name in annotator_names:
                pre_allocated_out = None
                if cam_id in self._output_buffers and annotator_name in self._output_buffers[cam_id]:
                    pre_allocated_out = self._output_buffers[cam_id][annotator_name]

                out, info = self.tiled_cameras[cam_id].get_data(annotator_name, out=pre_allocated_out)
                out_np = out.numpy()

                env_list = []
                for env_id in env_ids:
                    env_list.append({"data": out_np[env_id], "info": info})

                cam_data[annotator_name] = env_list
            data.append(cam_data)
        return data

    def reset(self, *, rebuild: bool = False):
        """
        Create the render products and annotators when none exist.
        With rebuild=True, release the existing ones first so that new ones are created.
        """
        if rebuild:
            self._release_captures()
        if not self.tiled_cameras:
            self.cameras = self.camera_manager.cameras
            self.camera_names = self.camera_manager.camera_names
            self.init_cameras()

    def retire_captures(self):
        """Retire the capture graphs before a world restart.

        The SyntheticData reset is process-wide: only a single-environment frozen task calls this.
        """
        # Bulk teardown validates graph handles. Individual annotator detach can
        # instead traverse stale dependencies after a native reset.
        from omni.syntheticdata import SyntheticData

        SyntheticData.Get().reset(usd=True, remove_activated_render_vars=True)
        self._release_captures()

    def _release_captures(self):
        for annotator in self.camera_params:
            annotator.detach()
        self.camera_params.clear()
        for camera in self.tiled_cameras:
            camera._clean_up_tiled_sensor()
        self.tiled_cameras.clear()
        self.annotator_type.clear()
        self.camera_prim_paths.clear()
        self._output_buffers.clear()

    def destroy(self):
        """
        Destroy the capture manager.
        This function will be called when we close the environment.
        """

        self._release_captures()
        # These lists belong to CameraManager; do not empty its state through an alias.
        self.cameras = []
        self.camera_names = []
