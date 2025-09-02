#!/usr/bin/env python3
import time
import math
import numpy as np

import imageio.v3 as iio
import viser

# -------- helpers --------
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

def load_pose_for_image(poses_path: str, image_name: str):
    """
    Pose file format line:
      <filename> r11 r12 r13 tx r21 r22 r23 ty r31 r32 r33 tz 0 0 0 1
    Returns (R, t).
    """
    with open(poses_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == image_name and len(parts) == 17:
                vals = list(map(float, parts[1:]))
                T = np.array(vals, dtype=np.float64).reshape(4, 4)
                return T[:3,:3], T[:3,3]
    raise FileNotFoundError(f"No matching pose line for {image_name} in {poses_path}")

# -------- main --------
def main():
    image_name = "000439.jpg"
    poses_path = "front_poses.txt"

    # 1) Load pose and image
    R, t = load_pose_for_image(poses_path, image_name)
    wxyz = mat_to_quat_wxyz(R)
    position = tuple(t.tolist())
    img = iio.imread(image_name)
    H, W = img.shape[:2]

    # Choose world size for the image plane (meters)
    target_width_m = 4.0
    target_height_m = target_width_m * (H / W)

    # Place the image 1 meter in front of the camera along its local +X axis.
    forward_world = (R @ np.array([1.0, 0.0, 0.0])).astype(np.float64)
    img_center = (t + 1.0 * forward_world)

    # 2) Start viser and add visuals
    server = viser.ViserServer()
    scene = server.scene

    # Pose frame
    scene.add_frame(
        name="/camera_front_pose",
        wxyz=wxyz,
        position=position,
        axes_length=0.8,
        axes_radius=0.02,
    )

    # Image plane — width & height are **positional** args in meters
    scene.add_image(
        "/camera_front_image",
        img,
        target_width_m,
        target_height_m,
        wxyz=wxyz,
        position=tuple(img_center.tolist()),
        # format is inferred from numpy array; omit or set format="jpeg" if needed
    )

    print("Open http://localhost:8080")
    while True:
        time.sleep(0.1)

if __name__ == "__main__":
    main()
