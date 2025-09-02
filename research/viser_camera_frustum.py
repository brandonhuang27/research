#!/usr/bin/env python3
# viser_carla_four_cams_frusta_centered_exact_plane_upright.py
import math, time, os
import imageio.v3 as iio
import numpy as np
import viser

# ---- Intrinsics (CARLA cameras) ----
H_FOV_DEG = 105.0
IMG_W, IMG_H = 1920, 1080

# ---- First-frame images ----
IMG_FRONT = "front_000356.jpg"
IMG_LEFT  = "left_000356.jpg"
IMG_RIGHT = "right_000356.jpg"
IMG_BACK  = "back_000356.jpg"

# ---------------- pose / math utils ----------------
def load_first_pose(path: str):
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
    # (w,x,y,z) * (w,x,y,z)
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
    # CARLA: +X forward, +Y right, +Z up
    hw = dist * math.tan(hfov / 2)
    hh = dist * math.tan(vfov  / 2)
    return np.array([
        [dist, -hw,  hh],
        [dist,  hw,  hh],
        [dist,  hw, -hh],
        [dist, -hw, -hh],
    ], float)

def frustum_points_world(R, t, hfov, vfov, dist, samples):
    tip = np.zeros((1, 3), float)
    corners = plane_corners_cam(hfov, vfov, dist)
    segs = []
    for c in corners:
        segs.append(np.linspace(tip[0], c, samples))         # tip → corners
    for i in range(4):
        a = corners[i]; b = corners[(i + 1) % 4]
        segs.append(np.linspace(a, b, samples))               # plane edges
    pts_cam = np.vstack(segs)
    pts_w = (pts_cam @ R.T) + t
    cols = np.zeros((pts_w.shape[0], 3), np.uint8)
    cols[:4 * samples] = [255, 0, 0]      # rays (red)
    cols[4 * samples:] = [180, 0, 180]    # edges (purple)
    return pts_w, cols

def image_center_in_world(R, t, dist):
    return (R @ np.array([dist, 0.0, 0.0])) + t

def read_image(path):
    if not path or not os.path.exists(path):
        return None, None
    img = iio.imread(path)
    fmt = "jpeg" if path.lower().endswith(".jpg") else "png"
    return img, fmt

# ---------------- draw helpers (with recenter) ----------------
def add_cam(scene, name, R, t, img_path, hfov, vfov,
            plane_dist, frustum_dist, image_scale, edge_samples,
            center_offset):
    """Draw camera after subtracting center_offset from its translation."""
    t0   = t - center_offset
    wxyz_cam = mat_to_quat_wxyz(R)
    pos  = tuple(t0.tolist())

    # Pose axes
    scene.add_frame(f"/{name}_pose", wxyz=wxyz_cam, position=pos,
                    axes_length=0.3 * frustum_dist, axes_radius=0.006 * frustum_dist)

    # Frustum
    fpts, fcols = frustum_points_world(R, t0, hfov, vfov, frustum_dist, edge_samples)
    scene.add_point_cloud(f"/{name}_frustum", points=fpts, colors=fcols, point_size=0.01 * frustum_dist)

    # Image plane: rotate +90° about local Y so image normal (+Z) aligns with camera +X,
    # then spin -90° about local Z (in-plane) to make the picture landscape.
    img, fmt = read_image(img_path)
    if img is not None:
        h, w = img.shape[:2]
        base_w  = 2 * plane_dist * math.tan(hfov / 2)
        plane_w = image_scale * base_w
        plane_h = plane_w * (h / float(w))
        center  = image_center_in_world(R, t0, plane_dist)

        q_align = quat_from_axis_angle((0, 1, 0), +90.0)   # align normal +Z -> +X
        q_spin  = quat_from_axis_angle((0, 0, 1), -90.0)   # rotate image content to landscape
        q_pre   = quat_mul(q_align, q_spin)                # apply spin in the image’s local frame
        wxyz_img = quat_mul(wxyz_cam, q_pre)

        scene.add_image(
            f"/{name}_image", img, float(plane_w), float(plane_h),
            format=fmt, wxyz=wxyz_img, position=tuple(center.tolist())
        )

# ---------------- main ----------------
def main():
    # Load first poses
    Rf, tf = load_first_pose("front_poses.txt")
    Rl, tl = load_first_pose("left_poses.txt")
    Rr, tr = load_first_pose("right_poses.txt")
    Rb, tb = load_first_pose("back_poses.txt")

    # Recenter cameras around their centroid
    all_pos = np.stack([tf, tl, tr, tb], axis=0)
    center_offset = all_pos.mean(axis=0)

    # Scene scale
    radius = float(np.max(np.linalg.norm(all_pos - center_offset, axis=1)))
    if radius < 1e-3:
        radius = 5.0

    hfov, vfov   = hfov_vfov(H_FOV_DEG, IMG_W, IMG_H)
    frustum_dist = max(1.5, 0.30 * radius)
    plane_dist   = frustum_dist        # image sits exactly on frustum base
    image_scale  = 1.0                 # same size as frustum base
    edge_samples = 60

    server = viser.ViserServer()
    scene  = server.scene
    scene.world_axes.visible = True

    add_cam(scene, "front", Rf, tf, IMG_FRONT, hfov, vfov,
            plane_dist, frustum_dist, image_scale, edge_samples, center_offset)
    add_cam(scene, "left",  Rl, tl, IMG_LEFT,  hfov, vfov,
            plane_dist, frustum_dist, image_scale, edge_samples, center_offset)
    add_cam(scene, "right", Rr, tr, IMG_RIGHT, hfov, vfov,
            plane_dist, frustum_dist, image_scale, edge_samples, center_offset)
    add_cam(scene, "back",  Rb, tb, IMG_BACK,  hfov, vfov,
            plane_dist, frustum_dist, image_scale, edge_samples, center_offset)

    # Nice starting view
    back_vec_world = -(Rf @ np.array([1.0, 0.0, 0.0]))
    tf0 = tf - center_offset
    eye = tf0 + 3.0 * radius * back_vec_world + np.array([0.0, 0.0, 1.2 * radius])
    target = (0.0, 0.0, 0.0)

    @server.on_client_connect
    def _on_connect(client: viser.ClientHandle):
        if hasattr(client.camera, "look_at"):
            client.camera.look_at(eye=tuple(eye.tolist()), target=target)

    print("Open http://localhost:8080")
    while True:
        time.sleep(0.2)

if __name__ == "__main__":
    main()
