"""Simulator workers copied into each native operation."""

# Each worker's review camera: dome light intensity, camera settings and lens settings.
CAMERA_RIGS = {
    "contact": {"light": 600, "camera": {"width": 800, "height": 640}, "lens": {}},
    "deformable": {"light": 600, "camera": {"width": 800, "height": 640}, "lens": {"clipping_range": (0.01, 100)}},
    "layout": {"light": 600, "camera": {"width": 960, "height": 720}, "lens": {}},
    "liquid": {"light": 600, "camera": {"width": 800, "height": 640}, "lens": {"clipping_range": (0.01, 100)}},
    "mechanism": {"light": 600, "camera": {"width": 800, "height": 640}, "lens": {}},
    "preview": {
        "light": 600,
        "camera": {"update_period": 0, "width": 960, "height": 720},
        "lens": {"clipping_range": (0.01, 100)},
    },
    "reset": {"light": 650, "camera": {"width": 800, "height": 640}, "lens": {"clipping_range": (0.01, 100)}},
    "robot": {"light": 600, "camera": {"width": 800, "height": 640}, "lens": {}},
    "slender": {"light": 650, "camera": {"width": 800, "height": 640}, "lens": {"clipping_range": (0.01, 100)}},
}


def camera_rig(rig, light_path, camera_path):
    """Spawn a worker's dome light and return its RGB camera; call inside the running Kit app."""
    from isaaclab.sensors import Camera, CameraCfg
    import isaaclab.sim as sim_utils

    settings = CAMERA_RIGS[rig]
    light = sim_utils.DomeLightCfg(intensity=settings["light"])
    light.func(light_path, light)
    lens = sim_utils.PinholeCameraCfg(focal_length=24, horizontal_aperture=32, **settings["lens"])
    return Camera(CameraCfg(prim_path=camera_path, data_types=["rgb"], spawn=lens, **settings["camera"]))


def save_frame(sim, camera, dt, path, renders=24):
    """Render without stepping physics, refresh the camera and save its RGB image."""
    from PIL import Image

    for _ in range(renders):
        sim.render()
        camera.update(dt, force_recompute=True)
    Image.fromarray(camera.data.output["rgb"][0].cpu().numpy()[:, :, :3]).save(path)
