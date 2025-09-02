#!/usr/bin/env python3
# viser_carla_four_cams_add_camera_frustum_correct_mapping.py
import math, os, time
import imageio.v3 as iio
import numpy as np

import viser
import viser.transforms as vtf  # SO3 utilities

# ====== Config ======
H_FOV_DEG = 105.0
IMG_W, IMG_H = 1920, 1080

IMG_FRONT = "front_000356.jpg"
IMG_LEFT  = "left_000356.jpg"
IMG_RIGHT = "right_000356.jpg"
IMG_BACK  = "back_000356.jpg"

POSE_FRONT = "front_poses.txt"
POSE_LEFT  = "left_poses.txt"
POSE_RIGHT = "right_poses.txt"
POSE_BACK  = "back_poses.txt"

# ====== IO / math ======
def load_first_pose(path: str):
    with open(path, "r") as f:
        for line in f:
            p = line.strip().split()
            if not p:
                continue
            if len(p) == 17: vals = list(map(float, p[1:]))   # "name + 16 floats"
            elif len(p) == 16: vals = list(map(float, p))     # "16 floats"
            else: continue
            T = np.array(vals, float).reshape(4, 4)
            return T[:3, :3], T[:3, 3]
    raise RuntimeError(f"No 4x4 pose in {path}")

def hfov_to_vfov(hfov_deg: float, w: int, h: int) -> float:
    hfov = math.radians(hfov_deg)
    return 2.0 * math.atan(math.tan(hfov / 2.0) * (h / float(w)))

def read_image(path: str):
    return iio.imread(path) if (path and os.path.exists(path)) else None

# ====== CARLA → Viser camera-basis mapping ======
# Viser expects: -Z forward, +X right, +Y up.
# CARLA camera:  +X forward, +Y right, +Z up.
# Map Viser camera unit vectors into CARLA camera coords:
#   e_vx -> e_cy,  e_vy -> e_cz,  e_vz -> -e_cx
M_VtoC = np.array([
    [ 0.0,  0.0, -1.0],   # column 1..3 are the images of e_vx, e_vy, e_vz in CARLA coords
    [ 1.0,  0.0,  0.0],
    [ 0.0,  1.0,  0.0],
], dtype=float)

def carla_R_to_viser_R(R_carla_c2w: np.ndarray) -> np.ndarray:
    # Convert camera->world rotation from CARLA basis to Viser basis
    return R_carla_c2w @ M_VtoC

# ====== Main ======
def main():
    # Load poses
    Rf_c, tf = load_first_pose(POSE_FRONT)
    Rl_c, tl = load_first_pose(POSE_LEFT)
    Rr_c, tr = load_first_pose(POSE_RIGHT)
    Rb_c, tb = load_first_pose(POSE_BACK)

    # Images / aspect / vfov
    img_front = read_image(IMG_FRONT)
    img_left  = read_image(IMG_LEFT)
    img_right = read_image(IMG_RIGHT)
    img_back  = read_image(IMG_BACK)

    if img_front is not None:
        h0, w0 = img_front.shape[:2]
        aspect = w0 / float(h0)
        vfov = hfov_to_vfov(H_FOV_DEG, w0, h0)
    else:
        aspect = IMG_W / float(IMG_H)
        vfov = hfov_to_vfov(H_FOV_DEG, IMG_W, IMG_H)

    # Recentering
    all_pos = np.stack([tf, tl, tr, tb], axis=0)
    center_offset = all_pos.mean(axis=0)
    radius = float(np.max(np.linalg.norm(all_pos - center_offset, axis=1)))
    if radius < 1e-3: radius = 5.0

    # Server
    server = viser.ViserServer()
    scene = server.scene
    scene.world_axes.visible = True

    # Nice starting view: behind front cam and a bit above
    back_vec_world = -(Rf_c @ np.array([1.0, 0.0, 0.0]))
    eye = (tf - center_offset) + 3.0 * radius * back_vec_world + np.array([0.0, 0.0, 1.2 * radius])
    target = (0.0, 0.0, 0.0)

    @server.on_client_connect
    def _on_connect(client: viser.ClientHandle):
        if hasattr(client.camera, "look_at"):
            client.camera.look_at(eye=tuple(eye.tolist()), target=target)

    # GUI (simple like the tutorial)
    with server.gui.add_folder("Cameras"):
        gui_scale = server.gui.add_slider("Frustum Scale", min=0.05, max=1.0, step=0.01, initial_value=0.30)
        gui_show_axes = server.gui.add_checkbox("Show Pose Axes", True)
        gui_show_images = server.gui.add_checkbox("Show Images on Frusta", True)

    scene.add_frame("/cams", show_axes=False)

    def add_cam(name, R_carla, t_world, img):
        t0 = t_world - center_offset
        Rv = carla_R_to_viser_R(R_carla)          # <-- correct mapping
        wxyz = vtf.SO3.from_matrix(Rv).wxyz

        fr = scene.add_camera_frustum(
            f"/cams/{name}",
            fov=vfov,
            aspect=aspect,
            scale=gui_scale.value,
            image=(img if (img is not None and gui_show_images.value) else None),
            wxyz=wxyz,
            position=tuple(t0.tolist()),
        )
        ax = scene.add_frame(
            f"/cams/{name}/axes",
            axes_length=0.15 * radius,
            axes_radius=0.01 * radius,
            show_axes=True,
            wxyz=wxyz,
            position=tuple(t0.tolist()),
        )
        ax.visible = gui_show_axes.value
        return fr, ax

    fr_f, ax_f = add_cam("front", Rf_c, tf, img_front)
    fr_l, ax_l = add_cam("left",  Rl_c, tl, img_left)
    fr_r, ax_r = add_cam("right", Rr_c, tr, img_right)
    fr_b, ax_b = add_cam("back",  Rb_c, tb, img_back)

    # Reactive updates
    @gui_scale.on_update
    def _(_e):
        s = gui_scale.value
        for fr in (fr_f, fr_l, fr_r, fr_b): fr.scale = s

    @gui_show_axes.on_update
    def _(_e):
        v = gui_show_axes.value
        for ax in (ax_f, ax_l, ax_r, ax_b): ax.visible = v

    @gui_show_images.on_update
    def _(_e):
        fr_f.image = img_front if gui_show_images.value and img_front is not None else None
        fr_l.image = img_left  if gui_show_images.value and img_left  is not None else None
        fr_r.image = img_right if gui_show_images.value and img_right is not None else None
        fr_b.image = img_back  if gui_show_images.value and img_back  is not None else None

    print("Open http://localhost:8080")
    while True:
        time.sleep(0.1)

if __name__ == "__main__":
    main()
