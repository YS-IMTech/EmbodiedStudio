# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Batch each camera's tiled render product into per-environment images.

Adapted from isaacsim.sensors.camera.camera_view (Isaac Sim 5.1.0). Changes:
- Keeps only construction, cleanup and batched get_data; the other methods and the axis constants are removed.
- Gives each view a fresh Fabric view identity and each render product (_render_product) a unique name.
- __del__ runs XFormPrim.__del__, then the cleanup, which also clears the annotators and can run twice.
- Supports only the rgb annotator and keeps its RGBA output as 4 channels; the reshape kernel copies every
  channel, without an offset, through one uint8 overload.
- get_data reads the resolution as (width, height), reuses output buffers (reallocated on a shape or device
  mismatch) and has no early return for empty data.
"""

from typing import Any, Sequence, Tuple
from uuid import uuid4

from isaacsim.core.prims import XFormPrim
import numpy as np
import omni.replicator.core as rep
import torch
import warp as wp

# The evaluator collects RGB only. The rgb annotator returns RGBA, kept as 4 channels.
ANNOTATOR_SPEC = {"rgb": {"name": "rgba", "channels": 4, "dtype": wp.uint8}}


def annotator_spec(annotator_type: str) -> dict:
    """Return the output spec of a supported annotator type."""
    spec = ANNOTATOR_SPEC.get(annotator_type)
    if spec is None:
        raise ValueError(
            f"Unsupported annotator type: {annotator_type}. Supported types are {list(ANNOTATOR_SPEC.keys())}"
        )
    return spec


@wp.kernel
def reshape_tiled_image(
    tiled_image_buffer: Any,
    batched_image: Any,
    image_height: int,
    image_width: int,
    num_channels: int,
    num_tiles_x: int,
):
    """Reshape a tiled image (height*width*num_channels*num_cameras,) to a batch of images (num_cameras, height, width, num_channels).

    Args:
        tiled_image_buffer: The input image buffer. Shape is ((height*width*num_channels*num_cameras,).
        batched_image: The output image. Shape is (num_cameras, height, width, num_channels).
        image_width: The width of the image.
        image_height: The height of the image.
        num_channels: The number of channels in the image.
        num_tiles_x: The number of tiles in x direction.
    """  # noqa: E501
    # get the thread id
    camera_id, height_id, width_id = wp.tid()
    # resolve the tile indices
    tile_x_id = camera_id % num_tiles_x
    tile_y_id = camera_id // num_tiles_x
    # compute the start index of the pixel in the tiled image buffer
    pixel_start = (
        num_channels * num_tiles_x * image_width * (image_height * tile_y_id + height_id)
        + num_channels * tile_x_id * image_width
        + num_channels * width_id
    )
    # copy the pixel values into the batched image
    for i in range(num_channels):
        batched_image[camera_id, height_id, width_id, i] = batched_image.dtype(tiled_image_buffer[pixel_start + i])


wp.overload(
    reshape_tiled_image,
    {
        "tiled_image_buffer": wp.array(dtype=wp.uint8),
        "batched_image": wp.array(dtype=wp.uint8, ndim=4),
    },
)


class CameraView(XFormPrim):
    """Provides high level functions to deal tiled/batched data from cameras

    .. list-table::
        :header-rows: 1

        * - Annotator type
            - Channels
            - Dtype
        * - ``"rgb"``
            - 4 (RGBA)
            - ``uint8``

    Args:
        prim_paths_expr: Prim paths regex to encapsulate all prims that match it. E.g.: "/World/Env[1-5]/Camera" will match
                         /World/Env1/Camera, /World/Env2/Camera..etc. Additionally a list of regex can be provided.
        camera_resolution: Resolution of each sensor (width, height).
        output_annotators: Annotator/sensor types to configure.
        name (str, optional): Shortname to be used as a key by Scene class.
                              Note: needs to be unique if the object is added to the Scene.
        positions Default positions in the world frame of the prim. Shape is (N, 3).
                  Defaults to None, which means left unchanged.
        translations: Default translations in the local frame of the prims (with respect to its parent prims). shape is (N, 3).
                      Defaults to None, which means left unchanged.
        orientations: Default quaternion orientations in the world/ local frame of the prim (depends if translation
                      or position is specified). Quaternion is scalar-first (w, x, y, z). Shape is (N, 4).
                      Defaults to None, which means left unchanged.
        scales: Local scales to be applied to the prim's dimensions. Shape is (N, 3).
                Defaults to None, which means left unchanged.
        visibilities: Set to False for an invisible prim in the stage while rendering.
                      Shape is (N,). Defaults to None.
        reset_xform_properties: True if the prims don't have the right set of xform properties (i.e: translate,
                                orient and scale) ONLY and in that order. Set this parameter to False if the object
                                were cloned using using the cloner api in isaacsim.core.cloner. Defaults to True.

    Raises:
        Exception: if translations and positions defined at the same time.
        Exception: No prim was matched using the prim_paths_expr provided.
    """  # noqa: E501

    def __init__(
        self,
        prim_paths_expr: str = None,
        name: str = "camera_prim_view",
        camera_resolution: Tuple[int, int] = (256, 256),
        output_annotators: Sequence[str] = ("rgb",),
        positions: np.ndarray | torch.Tensor | wp.array | None = None,
        translations: np.ndarray | torch.Tensor | wp.array | None = None,
        orientations: np.ndarray | torch.Tensor | wp.array | None = None,
        scales: np.ndarray | torch.Tensor | wp.array | None = None,
        visibilities: np.ndarray | torch.Tensor | wp.array | None = None,
        reset_xform_properties: bool = True,
    ):
        XFormPrim.__init__(
            self,
            prim_paths_expr=prim_paths_expr,
            name=name,
            positions=positions,
            translations=translations,
            orientations=orientations,
            scales=scales,
            visibilities=visibilities,
            reset_xform_properties=reset_xform_properties,
        )
        # XFormPrim tags Fabric prims with hash(self), then selects globally by
        # that tag. The tag survives view destruction/hard world reset, while
        # Python may reuse the object's address for a different camera. Use a
        # fresh identity before the first Fabric read to exclude retired views.
        # Parent initialization uses its default usd=True; fail closed if a
        # future runtime starts preparing Fabric earlier.
        if self._view_in_fabric_prepared:
            raise RuntimeError("Camera Fabric view was prepared before identity isolation")
        self._view_index_attr = "isaac_sim:view_index:camera_" + uuid4().hex
        self._output_annotators = output_annotators
        self._annotators = dict()
        self.camera_resolution = camera_resolution
        self._render_product = None
        self._setup_tiled_sensor()

    def __del__(self):
        XFormPrim.__del__(self)
        self._clean_up_tiled_sensor()

    def _clean_up_tiled_sensor(self):
        """Clean up the sensor by detaching annotators and destroying render products, and removing related prims."""
        if getattr(self, "_render_product", None) is not None:
            for annotator in self._annotators.values():
                annotator.detach([self._render_product.path])
            self._annotators.clear()
            self._render_product.destroy()
            self._render_product = None

    def _get_tiled_resolution(self, num_cameras, resolution) -> Tuple[int, int]:
        """Calculate the resolution for the tiled sensor based on the number of cameras and individual camera resolution.

        Args:
            num_cameras (int): Total number of cameras.
            resolution (Tuple[int, int]): Resolution of each individual camera.

        Returns:
            Tuple[int, int]: The total resolution for the tiled sensor layout.
        """  # noqa: E501
        num_rows = round(num_cameras**0.5)
        num_columns = (num_cameras + num_rows - 1) // num_rows

        return (num_columns * resolution[0], num_rows * resolution[1])

    def _setup_tiled_sensor(self):
        """Set up the tiled sensor, compute resolutions, attach annotators, and initiate the render process."""
        self._clean_up_tiled_sensor()

        self.tiled_resolution = self._get_tiled_resolution(len(self.prims), self.camera_resolution)
        self._render_product = rep.create.render_product_tiled(
            cameras=self.prim_paths,
            tile_resolution=self.camera_resolution,
            # HydraTexture.destroy matches graph paths by string prefix. Fresh
            # equal-length names keep sibling captures out of that match.
            name=f"capture_{uuid4().hex}",
        )
        # define the annotators based on defined types
        self._render_product_path = self._render_product.path
        for annotator_type in self._output_annotators:
            self._annotators[annotator_spec(annotator_type)["name"]] = rep.AnnotatorRegistry.get_annotator(
                annotator_type, device="cuda", do_array_copy=False
            )
        # attach the annotator to the render product
        for annotator in self._annotators.values():
            annotator.attach(self._render_product_path)

    def get_data(
        self,
        annotator_type: str,
        *,
        out: wp.array | None = None,
    ) -> Tuple[wp.array, dict[str, Any]]:
        """Fetch the specified annotator/sensor data for all cameras as a batch of images.

        Args:
            annotator_type: Annotator/sensor type from which fetch the data.
            out: Pre-allocated array to fill with the fetched data.

        Returns:
            2-items tuple. The first item is an array containing the fetched data (if ``out`` is defined,
            its instance will be returned). The second item is a dictionary containing additional information according
            to the requested annotator/sensor type.

        Raises:
            ValueError: If the specified annotator type is not supported.
            ValueError: If the specified annotator type is not configured when instantiating the object.
        """
        # get and check annotator specification
        spec = annotator_spec(annotator_type)
        if spec["name"] not in self._annotators:
            raise ValueError(
                f"The specified annotator type ({annotator_type}) was not configured. "
                f"Enable it when instantiating the object"
            )
        # Request the data on the output buffer's device, or on CUDA without one.
        output_device = "cuda" if out is None else str(out.device)
        # get the linear sensor data from the tiled annotator
        data = self._annotators[spec["name"]].get_data(device=output_device)
        # The annotator returns either the data alone or a dict of data and info.
        if isinstance(data, dict):
            tiled_data: wp.array = data["data"]
            info = data["info"]
        else:
            tiled_data: wp.array = data
            info = {}
        # define internal variables (rgb keeps all 4 RGBA channels)
        channels = spec["channels"]
        width, height = self.camera_resolution
        num_cameras = len(self.prims)

        # Reuse the output buffer unless it is missing or has another shape or device.
        shape = (num_cameras, height, width, channels)
        if out is None or out.shape != shape or out.device != tiled_data.device:
            out = wp.zeros(shape, dtype=spec["dtype"], device=tiled_data.device)

        # use a warp kernel to convert the linear sensor data to a batch of images
        num_tiles_x = self.tiled_resolution[0] // width
        wp.launch(
            kernel=reshape_tiled_image,
            dim=(num_cameras, height, width),
            inputs=[
                tiled_data.flatten(),
                out,
                height,
                width,
                channels,
                num_tiles_x,
            ],
            device=tiled_data.device,
        )
        return out, info
