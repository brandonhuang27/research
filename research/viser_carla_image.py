import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np

import viser


def main() -> None:
    server = viser.ViserServer()

    # Add a background image (use 000439.jpg in the same folder).
    # server.scene.set_background_image(
    #     iio.imread("000439.jpg"),
    #     format="jpeg",
    # )

    # Add main image.
    server.scene.add_image(
        "/img",
        iio.imread("000439.jpg"),
        4.0,
        4.0,
        format="jpeg",
        wxyz=(1.0, 0.0, 0.0, 0.0),
        position=(2.0, 2.0, 0.0),
    )

    while True:
        # server.scene.add_image(
        #     "/noise",
        #     np.random.randint(0, 256, size=(400, 400, 3), dtype=np.uint8),
        #     4.0,
        #     4.0,
        #     format="jpeg",
        #     wxyz=(1.0, 0.0, 0.0, 0.0),
        #     position=(2.0, 2.0, -1e-2),
        # )
        time.sleep(0.2)


if __name__ == "__main__":
    main()
