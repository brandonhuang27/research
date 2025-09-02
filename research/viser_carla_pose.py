#!/usr/bin/env python3
import time
import math
import numpy as np
import viser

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

def load_first_pose(path: str):
    """Read first non-empty line: either <img> + 16 floats or just 16 floats."""
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) == 17:
                vals = list(map(float, parts[1:]))
            elif len(parts) == 16:
                vals = list(map(float, parts))
            else:
                continue
            T = np.array(vals, dtype=np.float64).reshape(4, 4)
            return T[:3, :3], T[:3, 3]
    raise RuntimeError("No valid pose found in front_poses.txt")

def main():
    # Load pose
    R, t = load_first_pose("front_poses.txt")
    wxyz = mat_to_quat_wxyz(R)
    position = tuple(t.tolist())

    # Setup viser
    server = viser.ViserServer()
    scene = server.scene
    scene.world_axes.visible = True

    # Frame at origin so you always see *something*
    scene.add_frame(
        name="/origin",
        wxyz=(1.0, 0.0, 0.0, 0.0),
        position=(0.0, 0.0, 0.0),
        axes_length=1.0,
        axes_radius=0.02,
    )

    # Big pose frame so it’s easy to spot
    scene.add_frame(
        name="/camera_front_pose",
        wxyz=wxyz,
        position=position,
        axes_length=3.0,     # bigger axes for visibility
        axes_radius=0.04,
    )

    # Bright “marker” image at the pose (2m x 2m), oriented with the pose
    marker = np.ones((64, 64, 3), dtype=np.uint8) * 255
    marker[:, :32] = [255, 0, 0]   # half red / half white for contrast
    # Nudge the marker slightly forward along +X to avoid z-fighting with axes.
    forward_world = (R @ np.array([1.0, 0.0, 0.0])).astype(np.float64)
    marker_pos = (t + 0.1 * forward_world)  # 10 cm forward

    scene.add_image(
        "/pose_marker",
        marker,
        2.0,   # width (m)
        2.0,   # height (m)
        format="jpeg",
        wxyz=wxyz,
        position=tuple(marker_pos.tolist()),
    )

    # Print info + distance
    dist = float(np.linalg.norm(t))
    print("Open http://localhost:8080")
    print(f"Pose wxyz={wxyz}")
    print(f"Pose position={position} (distance from origin ~ {dist:.2f} m)")

    # (Optional) Try to teleport the first connected client camera to view the pose.
    # If the API doesn’t support setting camera programmatically, this will just be ignored.
    def maybe_teleport_camera():
        try:
            clients = server.get_clients()
            if not clients:
                return
            # Pick any one client.
            client = next(iter(clients.values()))
            # Put the viewer 8m behind the pose, looking toward it.
            back = -(R @ np.array([1.0, 0.0, 0.0]))
            eye = t + 8.0 * back + np.array([0.0, 0.0, 2.0])  # slight height
            # Some builds of viser expose a helper; fall back otherwise.
            if hasattr(client.camera, "look_at"):
                client.camera.look_at(eye=tuple(eye.tolist()), target=position)
            else:
                # If direct assignment is allowed in your version, uncomment:
                # client.camera.position = tuple(eye.tolist())
                pass
        except Exception:
            pass

    # Give yourself a couple seconds to connect in the browser, then try teleport once.
    for i in range(40):
        time.sleep(0.05)
        if i == 20:
            maybe_teleport_camera()

    # Keep server alive
    while True:
        time.sleep(0.25)

if __name__ == "__main__":
    main()
