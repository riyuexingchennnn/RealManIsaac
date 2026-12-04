"""Encode a complete three-camera sorting rollout from its recorded RGB observations."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def write_video(directory, row, output):
    record = json.loads((directory/"results.json").read_text())
    path = directory/row["trajectory_file"]
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    view = {"rig": "三视图", "head": "固定视图", "outer": "三视图 外缘", "blackout": "三路输入遮挡"}.get(directory.name, "三视图")
    model = "脚本专家" if record["mode"] == "expert" else "视觉行为克隆 · " + view
    font_file = subprocess.check_output(["fc-match", "-f", "%{file}", "Noto Sans CJK SC"], text=True)
    font = ImageFont.truetype(font_file, 22)
    reason = {"success": "成功", "timeout": "超时", "object_dropped": "掉落"}[row["task_result"]["reason"]]
    canvas = Image.new("RGB", (768, 600), "#152631")
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 8), f'基础红蓝分格排序   {model}   种子 {row["seed"]}   {reason}   1×', font=font)
    draw.text((22, 552), "原始俯视（策略收到黑帧）" if record.get("blackout_policy_rgb") else "独立俯视 RGB", font=font)
    draw.text((439, 294), "左腕", font=font)
    draw.text((439, 552), "右腕", font=font)
    with np.load(path, allow_pickle=False) as data:
        views = [(data[k], data["final_"+k], xy, size) for k, xy, size in
                 (("image", (0, 142), (384, 384)), ("left_wrist", (416, 50), (320, 240)),
                  ("right_wrist", (416, 307), (320, 240)))]
        steps = row["steps"]
        assert int(data["seed"]) == row["seed"] and bool(data["success"]) == row["success"]
        assert all(len(frames) == steps for frames, _, _, _ in views)
        cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "768x600", "-r", "20",
               "-i", "pipe:0", "-c:v", "libx264", "-threads", "2", "-crf", "17", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(output)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i in range(steps + 1):
                for frames, final, xy, size in views:
                    frame = final if i == steps else frames[i]
                    canvas.paste(Image.fromarray(frame).resize(size, Image.Resampling.LANCZOS), xy)
                proc.stdin.write(canvas.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Video encoder failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for row in json.loads((args.directory/"results.json").read_text())["episodes"]:
        if "trajectory_file" in row:
            write_video(args.directory, row, args.output/f"{args.directory.name}_{row['seed']}.mp4")
