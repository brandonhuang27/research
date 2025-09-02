#!/usr/bin/env python3
import math
import time
import numpy as np
import imageio.v3 as iio
import viser

# ---------------- Config ----------------
PLY_FILE            = "000356.ply"
IMAGE_FILE          = "000356.jpg"
CAMERA_POSES_FILE   = "front_poses.txt"   # lines: <imgname> + 16 floats
LIDAR_POSES_FILE    = "lidar_poses.txt"   # lines: <plyname> + 16 floats

# Toggle: True = camera-centric (camera at origin), False = world-centric
CAMERA_CENTRIC = True

# Visual scaling (works in both modes)
# IMAGE_WIDTH_FRAC  = 0.25   # image plane width ≈ 25% of cloud extent
# IMAGE_OFFSET_FRAC = 0.02   # offset ≈ 2% of extent
IMAGE_WIDTH_FRAC  = 0.06   # was 0.25
IMAGE_OFFSET_FRAC = 0.01   # was 0.02

# Which axis is “camera forward” (for placing the image plane):
# CARLA/Unreal cameras: "+X"
FORWARD_AXIS = "+X"  # "+X" | "+Y" | "+Z" | "-X" | "-Y" | "-Z"

# --------------- Helpers ----------------
def load_pose_for_name(path: str, name: str):
    """Find the line starting with `name` then parse the following 16 floats into a 4x4 matrix."""
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] != name:
                continue
            if len(parts) < 17:
                raise RuntimeError(f"Line for {name} in {path} must contain 16 floats.")
            vals = list(map(float, parts[1:17]))
            T = np.array(vals, dtype=np.float64).reshape(4, 4)
            return T[:3, :3], T[:3, 3]
    raise RuntimeError(f"No pose found for {name} in {path}")

def mat_to_quat_wxyz(R: np.ndarray):
    """3x3 rotation matrix -> (w, x, y, z) quaternion."""
    m = R
    t = np.trace(m)
    if t > 0.0:
        S = math.sqrt(t + 1.0) * 2.0
        w = 0.25 * S
        x = (m[2,1] - m[1,2]) / S
        y = (m[0,2] - m[2,0]) / S
        z = (m[1,0] - m[0,1]) / S
    else:
        if m[0,0] > m[1,1] and m[0,0] > m[2,2]:
            S = math.sqrt(1.0 + m[0,0] - m[1,1] - m[2,2]) * 2.0
            w = (m[2,1] - m[1,2]) / S
            x = 0.25 * S
            y = (m[0,1] + m[1,0]) / S
            z = (m[0,2] + m[2,0]) / S
        elif m[1,1] > m[2,2]:
            S = math.sqrt(1.0 + m[1,1] - m[0,0] - m[2,2]) * 2.0
            w = (m[0,2] - m[2,0]) / S
            x = (m[0,1] + m[1,0]) / S
            y = 0.25 * S
            z = (m[1,2] + m[2,1]) / S
        else:
            S = math.sqrt(1.0 + m[2,2] - m[0,0] - m[1,1]) * 2.0
            w = (m[1,0] - m[0,1]) / S
            x = (m[0,2] + m[2,0]) / S
            y = (m[1,2] + m[2,1]) / S
            z = 0.25 * S
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    return tuple(q.tolist())

def load_ply_points_colors(ply_path: str):
    """CARLA .ply: x y z intensity -> (points, RGB colors). (Points are in LiDAR sensor frame.)"""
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

def axis_vec(name: str) -> np.ndarray:
    tbl = {
        "+X": np.array([ 1.0,  0.0,  0.0]),
        "+Y": np.array([ 0.0,  1.0,  0.0]),
        "+Z": np.array([ 0.0,  0.0,  1.0]),
        "-X": np.array([-1.0,  0.0,  0.0]),
        "-Y": np.array([ 0.0, -1.0,  0.0]),
        "-Z": np.array([ 0.0,  0.0, -1.0]),
    }
    key = name.upper()
    return tbl.get(key, tbl["+X"])

def image_upright_quat(cam_R: np.ndarray, camera_centric: bool) -> tuple:
    """
    Build an orientation for the image so it stands upright and faces the camera forward.
    Assumes CARLA/Unreal camera axes in camera frame: forward +X, right +Y, up +Z.
    We construct a rotation whose columns are [right, up, forward].
    """
    # Camera-frame axes (column vectors)
    right_c = np.array([0.0, -1.0, 0.0])   # +Y
    up_c    = np.array([0.0, 0.0, -1.0])   # +Z
    fwd_c   = np.array([1.0, 0.0, 0.0])   # +X

    if camera_centric:
        R_img = np.column_stack((right_c, up_c, fwd_c))  # maps image local (+X right, +Y up, +Z normal) to camera frame
    else:
        R_img = cam_R @ np.column_stack((right_c, up_c, fwd_c))  # to world

    return mat_to_quat_wxyz(R_img)

# --------------- Main -------------------
def main():
    # Camera & LiDAR poses (world frame)
    cam_R, cam_t = load_pose_for_name(CAMERA_POSES_FILE, IMAGE_FILE)
    lid_R, lid_t = load_pose_for_name(LIDAR_POSES_FILE,   PLY_FILE)
    cam_wxyz = mat_to_quat_wxyz(cam_R)

    # Load data
    img = iio.imread(IMAGE_FILE)
    pts_lidar_sensor, cols = load_ply_points_colors(PLY_FILE)

    # First put LiDAR points into WORLD using the LiDAR world pose
    pts_world = (pts_lidar_sensor @ lid_R.T) + lid_t

    # Now decide what to draw depending on the mode
    if CAMERA_CENTRIC:
        # transform world -> camera using camera pose inverse
        Rt = cam_R.T
        pts_draw = (pts_world - cam_t) @ Rt
        pose_pos  = np.zeros(3)                 # camera drawn at origin
        pose_wxyz = (1.0, 0.0, 0.0, 0.0)        # identity
        forward   = axis_vec(FORWARD_AXIS)      # already in camera frame
    else:
        # Draw in world coordinates
        pts_draw = pts_world
        pose_pos  = cam_t
        pose_wxyz = cam_wxyz
        forward   = cam_R @ axis_vec(FORWARD_AXIS)

    # Scene extent for scaling
    mins, maxs = pts_draw.min(axis=0), pts_draw.max(axis=0)
    scene_extent = float(np.linalg.norm(maxs - mins)) or 10.0

    # Image plane size/placement
    h, w = img.shape[:2]
    width_m  = IMAGE_WIDTH_FRAC * scene_extent
    height_m = width_m * (h / float(w))
    image_pos = (pose_pos + IMAGE_OFFSET_FRAC * scene_extent * forward) if not CAMERA_CENTRIC \
                else (IMAGE_OFFSET_FRAC * scene_extent * forward)

    # === NEW: upright image orientation ===
    wxyz_img = image_upright_quat(cam_R, CAMERA_CENTRIC)

    # Start viser
    server = viser.ViserServer()
    scene = server.scene
    scene.world_axes.visible = True

    # World origin
    scene.add_frame(
        "/origin",
        wxyz=(1.0, 0.0, 0.0, 0.0),
        position=(0.0, 0.0, 0.0),
        axes_length=1.0,
        axes_radius=0.02,
    )

    # Camera pose frame
    scene.add_frame(
        "/camera_front_pose",
        wxyz=pose_wxyz,
        position=tuple(pose_pos.tolist()),
        axes_length=3.0,
        axes_radius=0.04,
    )

    # LiDAR cloud
    scene.add_point_cloud(
        "/lidar_cloud",
        points=pts_draw,
        colors=cols,
        point_size=0.04,
    )

    # Image plane — now upright
    scene.add_image(
        "/camera_image",
        img,
        float(width_m),
        float(height_m),
        format="jpeg" if IMAGE_FILE.lower().endswith(".jpg") else "png",
        wxyz=wxyz_img,
        position=tuple(image_pos.tolist()),
    )

    # Optional: teleport the browser camera to a nice view
    def maybe_teleport_camera():
        try:
            clients = server.get_clients()
            if not clients:
                return
            client = next(iter(clients.values()))
            if CAMERA_CENTRIC:
                eye = np.array([-0.35 * scene_extent, 0.0, 0.15 * scene_extent])
                target = (0.0, 0.0, 0.0)
            else:
                back = -(cam_R @ np.array([1.0, 0.0, 0.0]))
                eye = cam_t + 0.3 * scene_extent * back + np.array([0.0, 0.0, 0.1 * scene_extent])
                target = tuple(pose_pos.tolist())
            if hasattr(client.camera, "look_at"):
                client.camera.look_at(eye=tuple(eye.tolist()), target=target)
        except Exception:
            pass

    print("Open http://localhost:8080")
    print(f"Mode: {'CAMERA-CENTRIC' if CAMERA_CENTRIC else 'WORLD-CENTRIC'} | extent ≈ {scene_extent:.2f} m | forward={FORWARD_AXIS}")
    for i in range(40):
        time.sleep(0.05)
        if i == 20:
            maybe_teleport_camera()

    while True:
        time.sleep(0.25)

if __name__ == "__main__":
    main()
