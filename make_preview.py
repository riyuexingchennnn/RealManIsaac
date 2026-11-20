"""Encode a recorded simulation episode as an H.264 video, without altering frames."""
import argparse
from pathlib import Path
import av
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output video path")
    with np.load(args.episode, allow_pickle=False) as data:
        images, fps = data["image"], int(data["fps"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(args.output), "w") as container:
            stream = container.add_stream("libx264", rate=fps)
            stream.width, stream.height = images.shape[2], images.shape[1]
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "fast"}
            for image in images:
                for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    print(args.output)


if __name__ == "__main__":
    main()
