"""Encode one successful RGB trajectory with task, model, and speed labels."""
import argparse
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task-label", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--speed-label", default="1x, 20 Hz")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output video path")
    with np.load(args.episode, allow_pickle=False) as data:
        images, fps = data["image"], int(data["fps"])
        if not len(images):
            parser.error("Episode contains no RGB frames")
        frames = [*images]
        if "final_image" in data:
            frames.append(data["final_image"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(args.output), "w") as container:
            stream = container.add_stream("libx264", rate=fps)
            scale = 4
            header_height = 64
            stream.width, stream.height = images.shape[2] * scale, images.shape[1] * scale + header_height
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "19", "preset": "fast"}
            label_font = ImageFont.truetype(FONT_PATH, 28)
            for frame in frames:
                canvas = Image.new("RGB", (stream.width, stream.height), "white")
                resized = Image.fromarray(frame).resize((stream.width, stream.width), Image.Resampling.BILINEAR)
                canvas.paste(resized, (0, header_height))
                draw = ImageDraw.Draw(canvas)
                label = f"{args.task_label} | {args.model_label} | {args.speed_label}"
                draw.text((12, 12), label, font=label_font, fill=(30, 42, 46))
                for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    print(args.output)


if __name__ == "__main__":
    main()
