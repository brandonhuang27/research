#!/usr/bin/env python3
# fused_viz_lidar_fourcams_frustumapi_spin180.py
#
# Four camera frusta (textured) + LiDAR in one Viser scene, using add_camera_frustum.
# CARLA camera basis:  +X forward, +Y right, +Z up
# Frustum local basis: +X right, +Y up,  (±)Z forward   <-- selectable below
# Option B applied: rotate the image plane 180° in-place (around local Z) so
# upside-down textures become upright without touching pixel data.

import math, time, os
import imageio.v3 as iio
import numpy as np
import viser

# ===================== Config =====================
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

PLY_FILE         = "000356.ply"
LIDAR_POSES_FILE = "lidar_poses.txt"  # lines: <plyname> + 16 floats

# True  => camera-centric (front cam = origin/axes)
# False => world-centric (recenter by camera centroid)
CAMERA_CENTRIC = False

# Frustum sizing / visuals
FRUSTUM_SCALE = 0.30     # frustum depth ≈ 0.30 * camera radius (min 1.5 m)
AXES_SCALE    = 0.30     # pose axes length relative to frustum depth

# -------- Orientation knobs --------
# If your runtime expects -Z forward (OpenGL-style), set this True; otherwise False.
FRUSTUM_NEG_Z_FORWARD = False

# Option B: spin image 180° in-plane (around local Z). Fixes upside-down textures.
SPIN_IMAGE_180 = True

# ===================== Utils =====================
def load_first_pose(path: str):
    """Read the first 4x4 in a pose file (either 'name 16floats' or just '16floats')."""
    with open(path, "r") as f:
        for line in f:
            p = line.strip().split()
            if not p:
                continue
            if len(p) == 17:
                vals = list(map(float, p[1:]))
            elif len(p) == 16:
                vals = list(map(float, p))
            else:
                continue
            T = np.array(vals, float).reshape(4, 4)
            return T[:3, :3], T[:3, 3]
    raise RuntimeError(f"No 4x4 pose in {path}")

def load_pose_for_name(path: str, name: str):
    """Find line starting with `name`, then parse 16 floats to 4x4."""
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts or parts[0] != name:
                continue
            vals = list(map(float, parts[1:17]))
            T = np.array(vals, dtype=np.float64).reshape(4, 4)
            return T[:3, :3], T[:3, 3]
    raise RuntimeError(f"No pose found for {name} in {path}")

def mat_to_quat_wxyz(R: np.ndarray):
    """3x3 rotation matrix -> (w,x,y,z) quaternion."""
    m = R; tr = float(np.trace(m))
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (m[2,1] - m[1,2]) / S
        y = (m[0,2] - m[2,0]) / S
        z = (m[1,0] - m[0,1]) / S
    else:
        i = int(np.argmax([m[0,0], m[1,1], m[2,2]]))
        if i == 0:
            S = math.sqrt(1.0 + m[0,0] - m[1,1] - m[2,2]) * 2.0
            w = (m[2,1] - m[1,2]) / S; x = 0.25 * S
            y = (m[0,1] + m[1,0]) / S; z = (m[0,2] + m[2,0]) / S
        elif i == 1:
            S = math.sqrt(1.0 + m[1,1] - m[0,0] - m[2,2]) * 2.0
            w = (m[0,2] - m[2,0]) / S
            x = (m[0,1] + m[1,0]) / S; y = 0.25 * S
            z = (m[1,2] + m[2,1]) / S
        else:
            S = math.sqrt(1.0 + m[2,2] - m[0,0] - m[1,1]) * 2.0
            w = (m[1,0] - m[0,1]) / S
            x = (m[0,2] + m[2,0]) / S; y = (m[1,2] + m[2,1]) / S
            z = 0.25 * S
    q = np.array([w, x, y, z], float)
    q /= np.linalg.norm(q)
    return tuple(q.tolist())

def hfov_vfov(hfov_deg, w, h):
    """Return (hfov_rad, vfov_rad)."""
    hfov = math.radians(hfov_deg)
    vfov = 2 * math.atan(math.tan(hfov / 2) * (h / float(w)))
    return hfov, vfov

def read_image(path):
    if not path or not os.path.exists(path):
        return None
    return iio.imread(path)

def load_ply_points_colors(ply_path: str):
    """Assume ASCII PLY with columns: x y z intensity."""
    with open(ply_path, "r") as f:
        lines = f.readlines()
    start = 0
    for i, line in enumerate(lines):
        if line.strip() == "end_header":
            start = i + 1
            break
    data = np.loadtxt(lines[start:], dtype=np.float32)
    points = data[:, :3].astype(np.float64)
    intensities = data[:, 3]
    i_norm = (intensities - intensities.min()) / (np.ptp(intensities) + 1e-6)
    colors = np.zeros((len(points), 3), dtype=np.uint8)
    colors[:, 0] = (i_norm * 255).astype(np.uint8)          # R
    colors[:, 2] = ((1.0 - i_norm) * 255).astype(np.uint8)  # B
    return points, colors

# ===================== Frame math =====================
def build_world_to_draw(front_R_c2w, front_t_w, cams_t_w, camera_centric: bool):
    """
    Return (M_row, base_t) where for any world point p_w:
        p_d = (p_w - base_t) @ M_row
    For vectors: v_d = v_w @ M_row
    camera-centric: M_row = R_front^T, base_t = t_front
    world-centric : M_row = I,         base_t = mean(camera positions)
    """
    if camera_centric:
        M_row = front_R_c2w.T
        base_t = front_t_w
    else:
        M_row = np.eye(3, dtype=float)
        base_t = cams_t_w.mean(axis=0)
    return M_row, base_t

def cam_pose_in_draw(R_c2w, t_w, M_row, base_t):
    """
    Compute camera->draw rotation matrix and translation.
    Columns of returned R_c2d are [fwd, rgt, up] in DRAW frame.
    """
    fwd_w = np.array([1.0, 0.0, 0.0]) @ R_c2w.T
    rgt_w = np.array([0.0, 1.0, 0.0]) @ R_c2w.T
    up_w  = np.array([0.0, 0.0, 1.0]) @ R_c2w.T

    fwd_d = fwd_w @ M_row
    rgt_d = rgt_w @ M_row
    up_d  = up_w  @ M_row

    R_c2d = np.column_stack((fwd_d, rgt_d, up_d))
    # Orthonormalize numerically
    u, _, vT = np.linalg.svd(R_c2d)
    R_c2d = (u @ vT)

    t_d = (t_w - base_t) @ M_row
    return R_c2d, t_d

# ===================== Draw helpers =====================
def add_cam_frustum(scene, name, R_c2d, t_d, img, vfov_rad, aspect, frustum_depth):
    """
    Map CARLA basis (columns of R_c2d = [fwd, right, up]) to frustum object basis.
    If NEG_Z forward: columns = [right, up, -forward]
    If POS_Z forward: columns = [right, up,  forward]
    Then (Option B) apply a 180° local spin around +Z to flip the texture upright.
    """
    if FRUSTUM_NEG_Z_FORWARD:
        R_obj = np.column_stack((R_c2d[:, 1], R_c2d[:, 2], -R_c2d[:, 0]))
    else:
        R_obj = np.column_stack((R_c2d[:, 1], R_c2d[:, 2],  R_c2d[:, 0]))

    if SPIN_IMAGE_180:
        # 180° local rotation about frustum +Z (image-plane normal)
        R_spin180 = np.array([[-1.0, 0.0, 0.0],
                              [ 0.0,-1.0, 0.0],
                              [ 0.0, 0.0, 1.0]], float)
        R_obj = R_obj @ R_spin180  # right-multiply = rotate in the object's local frame

    wxyz_obj = mat_to_quat_wxyz(R_obj)

    # Optional pose frame (shows CARLA axes at the cam)
    scene.add_frame(
        f"/{name}_pose",
        wxyz=mat_to_quat_wxyz(R_c2d),
        position=tuple(t_d.tolist()),
        axes_length=float(AXES_SCALE * frustum_depth),
        axes_radius=float(0.006 * frustum_depth),
    )

    scene.add_camera_frustum(
        f"/{name}_frustum",
        fov=float(vfov_rad),        # vertical FOV (radians)
        aspect=float(aspect),       # width / height
        scale=float(frustum_depth), # distance to the image plane
        image=img,                  # numpy array (H,W,[3|4])
        wxyz=wxyz_obj,
        position=tuple(t_d.tolist()),
    )

# ===================== Main =====================
def main():
    # ---- Load camera poses (first pose per file) ----
    Rf, tf = load_first_pose(POSE_FRONT)
    Rl, tl = load_first_pose(POSE_LEFT)
    Rr, tr = load_first_pose(POSE_RIGHT)
    Rb, tb = load_first_pose(POSE_BACK)

    cams_t = np.stack([tf, tl, tr, tb], axis=0)
    M_row, base_t = build_world_to_draw(Rf, tf, cams_t, CAMERA_CENTRIC)

    # ---- Convert each camera pose into DRAW frame ----
    Rf_d, tf_d = cam_pose_in_draw(Rf, tf, M_row, base_t)
    Rl_d, tl_d = cam_pose_in_draw(Rl, tl, M_row, base_t)
    Rr_d, tr_d = cam_pose_in_draw(Rr, tr, M_row, base_t)
    Rb_d, tb_d = cam_pose_in_draw(Rb, tb, M_row, base_t)

    # ---- Scene scale from camera cluster ----
    cam_positions_draw = np.stack([tf_d, tl_d, tr_d, tb_d], axis=0)
    radius = float(np.max(np.linalg.norm(cam_positions_draw, axis=1)))
    if radius < 1e-3:
        radius = 5.0

    # ---- Frustum sizing ----
    hfov, vfov   = hfov_vfov(H_FOV_DEG, IMG_W, IMG_H)  # vfov in radians
    aspect = IMG_W / float(IMG_H)
    frustum_depth = max(1.5, FRUSTUM_SCALE * radius)

    # ---- Load images ----
    imgF = read_image(IMG_FRONT)
    imgL = read_image(IMG_LEFT)
    imgR = read_image(IMG_RIGHT)
    imgB = read_image(IMG_BACK)

    # ---- Load LiDAR and transform to DRAW frame ----
    pts_sensor, cols = load_ply_points_colors(PLY_FILE)
    lid_R, lid_t     = load_pose_for_name(LIDAR_POSES_FILE, PLY_FILE)   # sensor -> world
    pts_world = (pts_sensor @ lid_R.T) + lid_t
    pts_draw  = (pts_world - base_t) @ M_row

    # Point size tuned by overall extent
    mins, maxs = pts_draw.min(axis=0), pts_draw.max(axis=0)
    scene_extent = float(np.linalg.norm(maxs - mins)) or (6.0 * radius)
    pt_size = 0.0035 * scene_extent

    # ---- Viser scene ----
    server = viser.ViserServer()
    scene  = server.scene
    scene.world_axes.visible = True

    # World/draw origin
    scene.add_frame("/origin", wxyz=(1.0,0.0,0.0,0.0), position=(0.0,0.0,0.0),
                    axes_length=0.5 * radius, axes_radius=0.01 * radius)

    # LiDAR point cloud (in DRAW frame)
    scene.add_point_cloud("/lidar_cloud", points=pts_draw, colors=cols, point_size=pt_size)

    # ---- Four camera frusta (with images) ----
    add_cam_frustum(scene, "front", Rf_d, tf_d, imgF, vfov, aspect, frustum_depth)
    add_cam_frustum(scene, "left",  Rl_d, tl_d, imgL, vfov, aspect, frustum_depth)
    add_cam_frustum(scene, "right", Rr_d, tr_d, imgR, vfov, aspect, frustum_depth)
    add_cam_frustum(scene, "back",  Rb_d, tb_d, imgB, vfov, aspect, frustum_depth)

    # ---- Nice initial camera view ----
    back_vec_draw = -Rf_d[:, 0]                    # -forward in draw frame
    eye = tf_d + 3.0 * radius * back_vec_draw + np.array([0.0, 0.0, 1.2 * radius])
    target = (0.0, 0.0, 0.0)

    @server.on_client_connect
    def _on_connect(client: viser.ClientHandle):
        if hasattr(client.camera, "look_at"):
            client.camera.look_at(eye=tuple(eye.tolist()), target=target)

    print("Open http://localhost:8080")
    print(f"Mode: {'CAMERA-CENTRIC (front cam)' if CAMERA_CENTRIC else 'WORLD-CENTRIC (centroid)'}")
    print("Frustum basis:", "(-Z forward)" if FRUSTUM_NEG_Z_FORWARD else "(+Z forward)")
    print("Spin image 180°:", SPIN_IMAGE_180)
    while True:
        time.sleep(0.2)

if __name__ == "__main__":
    main()
