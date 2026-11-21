"""Extract a high-resolution Isaac Sim scene view for the LaTeX report."""
import argparse
from pathlib import Path

import av
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--frame", type=int, default=120)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/report_assets/overview_1080p.jpg")
    args = parser.parse_args()
    if args.video.is_absolute():
        video_path = args.video
    else:
        video_path = ROOT / args.video
    if args.output.is_absolute():
        output_path = args.output
    else:
        output_path = ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        if stream.width != 1920 or stream.height != 1080 or stream.average_rate != 20:
            raise ValueError("Report image source must be a native 1920x1080, 20 fps video")
        for index, frame in enumerate(container.decode(video=0)):
            if index == args.frame:
                image = frame.to_image().crop((0, 0, 1920, 988))
                image.save(output_path, format="JPEG", quality=96, optimize=True)
                print(output_path)
                return
    raise IndexError(f"Frame {args.frame} does not exist in {video_path}")


if __name__ == "__main__":
    main()
