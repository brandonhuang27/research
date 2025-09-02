#!/usr/bin/env python3
# fused_viz_lidar_fourcams.py
import math, time, os
import imageio.v3 as iio
import numpy as np
import viser

# ===================== Config =====================
# ---- Intrinsics (CARLA cameras) ----
H_FOV_DEG = 105.0
IMG_W, IMG_H = 1920, 1080

# ---- Camera images (first frame) ----
IMG_FRONT = "front_000356.jpg"
IMG_LEFT  = "left_000356.jpg"
IMG_RIGHT = "right_000356.jpg"
IMG_BACK  = "back_000356.jpg"

# ---- Pose files (first pose per file for cams; name-matched for LiDAR) ----
POSE_FRONT = "front_poses.txt"
POSE_LEFT  = "left_poses.txt"
POSE_RIGHT = "right_poses.txt"
POSE_BACK  = "back_poses.txt"

PLY_FILE            = "000356.ply"
LIDAR_POSES_FILE    = "lidar_poses.txt"   # lines: <plyname> + 16 floats

# ---- Visualization mode ----
# True  => camera-centric (front cam = origin/axes)
# False => world-centric (recenter by camera centroid)
CAMERA_CENTRIC = False

# ---- Frustum and image plane tuning ----
EDGE_SAMPLES   = 60             # smoothness of frustum edges
IMAGE_SCALE    = 1.0            # 1.0 => plane matches frustum base size
FRUSTUM_SCALE  = 0.30           # frustum depth ≈ 0.30 * camera radius (min 1.5 m)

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
            if len(parts) < 17:
                raise RuntimeError(f"Line for {name} in {path} must contain 16 floats.")
            vals = list(map(float, parts[1:17]))
            T = np.array(vals, dtype=np.float64).reshape(4, 4)
            return T[:3, :3], T[:3, 3]
    raise RuntimeError(f"No pose found for {name} in {path}")

def mat_to_quat_wxyz(R: np.ndarray):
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

def quat_mul(q1, q2):
    w1,x1,y1,z1 = q1
    w2,x2,y2,z2 = q2
    return (
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    )

def quat_from_axis_angle(axis, deg):
    ax = np.asarray(axis, float)
    ax /= np.linalg.norm(ax)
    half = math.radians(deg) / 2.0
    s = math.sin(half)
    return (math.cos(half), *(ax*s))

def hfov_vfov(hfov_deg, w, h):
    hfov = math.radians(hfov_deg)
    vfov = 2 * math.atan(math.tan(hfov / 2) * (h / float(w)))
    return hfov, vfov

def plane_corners_cam(hfov, vfov, dist):
    # CARLA camera axes: +X forward, +Y right, +Z up
    hw = dist * math.tan(hfov / 2)
    hh = dist * math.tan(vfov  / 2)
    return np.array([
        [dist, -hw,  hh],
        [dist,  hw,  hh],
        [dist,  hw, -hh],
        [dist, -hw, -hh],
    ], float)

def frustum_points_draw(R_c2d, t_d, hfov, vfov, dist, samples):
    """Frustum line segments in DRAW frame from camera->draw (R_c2d) and t_draw."""
    tip = np.zeros((1, 3), float)
    corners = plane_corners_cam(hfov, vfov, dist)
    segs = []
    for c in corners:
        segs.append(np.linspace(tip[0], c, samples))           # tip → corners
    for i in range(4):
        a = corners[i]; b = corners[(i + 1) % 4]
        segs.append(np.linspace(a, b, samples))                 # plane edges
    pts_cam = np.vstack(segs)
    pts_d = (pts_cam @ R_c2d.T) + t_d
    cols = np.zeros((pts_d.shape[0], 3), np.uint8)
    cols[:4 * samples] = [255, 0, 0]      # rays (red)
    cols[4 * samples:] = [180, 0, 180]    # edges (purple)
    return pts_d, cols

def read_image(path):
    if not path or not os.path.exists(path):
        return None, None
    img = iio.imread(path)
    fmt = "jpeg" if path.lower().endswith(".jpg") else "png"
    return img, fmt

def load_ply_points_colors(ply_path: str):
    """Assume CARLA binary-ascii PLY with columns: x y z intensity."""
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
    For vectors (no translation): v_d = v_w @ M_row
    - camera-centric: M_row = R_front^T, base_t = t_front
    - world-centric : M_row = I,         base_t = mean(camera positions)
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
      - Translation: t_d = (t_w - base_t) @ M_row
      - Rotation: columns are camera axes expressed in draw frame
        (CARLA: +X fwd, +Y right, +Z up)
    """
    # Camera local axes in world (row-vector convention)
    fwd_w = np.array([1.0, 0.0, 0.0]) @ R_c2w.T
    rgt_w = np.array([0.0, 1.0, 0.0]) @ R_c2w.T
    up_w  = np.array([0.0, 0.0, 1.0]) @ R_c2w.T

    # Map to draw frame (vectors: multiply by M_row, no translation)
    fwd_d = fwd_w @ M_row
    rgt_d = rgt_w @ M_row
    up_d  = up_w  @ M_row

    # Stack as columns (see frustum_points mapping)
    R_c2d = np.column_stack((fwd_d, rgt_d, up_d))
    # Orthonormalize a touch (numerical hygiene)
    u, _, vT = np.linalg.svd(R_c2d)
    R_c2d = (u @ vT)

    t_d = (t_w - base_t) @ M_row
    return R_c2d, t_d

# ===================== Draw helpers =====================
def add_cam(scene, name, R_c2d, t_d, img_path, hfov, vfov,
            plane_dist, frustum_dist, image_scale, edge_samples):
    """Draw one camera: axes, frustum, and its image on the frustum base."""
    pos = tuple(t_d.tolist())
    wxyz_cam = mat_to_quat_wxyz(R_c2d)

    # Pose axes
    scene.add_frame(f"/{name}_pose", wxyz=wxyz_cam, position=pos,
                    axes_length=0.3 * frustum_dist, axes_radius=0.006 * frustum_dist)

    # Frustum (in draw frame)
    fpts, fcols = frustum_points_draw(R_c2d, t_d, hfov, vfov, frustum_dist, edge_samples)
    scene.add_point_cloud(f"/{name}_frustum", points=fpts, colors=fcols, point_size=0.01 * frustum_dist)

    # Image plane: rotate +90° about local Y (normal +Z -> +X), then spin -90° about local Z to landscape
    img, fmt = read_image(img_path)
    if img is None:
        return
    h, w = img.shape[:2]
    base_w  = 2 * plane_dist * math.tan(hfov / 2)
    plane_w = image_scale * base_w
    plane_h = plane_w * (h / float(w))

    # Plane center = camera origin + forward * plane_dist
    center = t_d + R_c2d[:, 0] * plane_dist

    q_align = quat_from_axis_angle((0, 1, 0), +90.0)
    q_spin  = quat_from_axis_angle((0, 0, 1), -90.0)
    q_pre   = quat_mul(q_align, q_spin)
    wxyz_img = quat_mul(wxyz_cam, q_pre)

    scene.add_image(
        f"/{name}_image", img, float(plane_w), float(plane_h),
        format=fmt, wxyz=wxyz_img, position=tuple(center.tolist())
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
    hfov, vfov   = hfov_vfov(H_FOV_DEG, IMG_W, IMG_H)
    frustum_dist = max(1.5, FRUSTUM_SCALE * radius)
    plane_dist   = frustum_dist
    image_scale  = IMAGE_SCALE
    edge_samples = EDGE_SAMPLES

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

    # Four cameras
    add_cam(scene, "front", Rf_d, tf_d, IMG_FRONT, hfov, vfov, plane_dist, frustum_dist, image_scale, edge_samples)
    add_cam(scene, "left",  Rl_d, tl_d, IMG_LEFT,  hfov, vfov, plane_dist, frustum_dist, image_scale, edge_samples)
    add_cam(scene, "right", Rr_d, tr_d, IMG_RIGHT, hfov, vfov, plane_dist, frustum_dist, image_scale, edge_samples)
    add_cam(scene, "back",  Rb_d, tb_d, IMG_BACK,  hfov, vfov, plane_dist, frustum_dist, image_scale, edge_samples)

    # ---- Nice initial camera view ----
    # Look at the cluster from behind the front camera and slightly above
    back_vec_draw = -Rf_d[:, 0]                    # -forward in draw frame
    eye = tf_d + 3.0 * radius * back_vec_draw + np.array([0.0, 0.0, 1.2 * radius])
    target = (0.0, 0.0, 0.0)

    @server.on_client_connect
    def _on_connect(client: viser.ClientHandle):
        if hasattr(client.camera, "look_at"):
            client.camera.look_at(eye=tuple(eye.tolist()), target=target)

    print("Open http://localhost:8080")
    print(f"Mode: {'CAMERA-CENTRIC (front cam)' if CAMERA_CENTRIC else 'WORLD-CENTRIC (centroid)'}")
    while True:
        time.sleep(0.2)

if __name__ == "__main__":
    main()
