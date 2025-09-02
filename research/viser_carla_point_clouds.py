import numpy as np
import viser


def load_ply_points_colors(ply_path: str):
    """Load point cloud and color data from a PLY file saved by CARLA."""
    with open(ply_path, "r") as f:
        lines = f.readlines()

    # Find where the header ends
    end_header_idx = 0
    for i, line in enumerate(lines):
        if line.strip() == "end_header":
            end_header_idx = i + 1
            break

    # Load point data (CARLA stores x y z Intensity)
    data = np.loadtxt(lines[end_header_idx:], dtype=np.float32)
    points = data[:, :3]

    # Color map based on intensity
    intensities = data[:, 3]
    norm_intensities = (intensities - intensities.min()) / (
        intensities.max() - intensities.min() + 1e-6
    )
    colors = np.zeros((len(points), 3), dtype=np.uint8)
    colors[:, 0] = (norm_intensities * 255).astype(np.uint8)  # Red channel
    colors[:, 2] = ((1 - norm_intensities) * 255).astype(np.uint8)  # Blue channel

    return points, colors


def main():
    server = viser.ViserServer()

    # Hardcoded PLY file (must be in same folder as this script)
    ply_path = "000439.ply"

    print(f"Loading {ply_path}...")
    points, colors = load_ply_points_colors(ply_path)

    # Add point cloud to viser scene
    server.scene.add_point_cloud(
        name="/carla_lidar_cloud",
        points=points,
        colors=colors,
        point_size=0.05,
    )

    print("LiDAR point cloud visualization loaded!")
    print(f"File: {ply_path}")
    print("Visit: http://localhost:8080")

    while True:
        pass


if __name__ == "__main__":
    main()
