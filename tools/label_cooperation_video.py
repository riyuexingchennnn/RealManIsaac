"""Label an uncut three-camera rollout using the controller, seed and result in its JSON."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

NAMES = {"air_handoff": "空中物块交接", "tray_carry": "双臂共同搬运托盘", "hold_fill": "左臂悬持容器，右臂装填"}


def label(source, seed, output):
    log = json.loads((source/"results.json").read_text())
    row, = [r for r in log["episodes"] if r["seed"] == seed and "video" in r]
    model = "脚本专家" if log["mode"] == "expert" else "SmolVLA 0.45B"
    if log.get("policy_type") == "single_task_visual_bc":
        model = "逐任务视觉行为克隆"
    result = {"success": "成功", "timeout": "超时", "object_dropped": "掉落"}[row["reason"]]
    font_path = subprocess.check_output(["fc-match", "-f", "%{file}", "Noto Sans CJK SC"], text=True)
    def font(px):
        return ImageFont.truetype(font_path, px)
    canvas = Image.new("RGB", (800, 904), "#14272e")
    draw = ImageDraw.Draw(canvas)
    draw.text((17, 6), NAMES[log["task"]], font=font(29), fill="#ffffff")
    draw.text((17, 51), f"{model}    ·    种子 {seed}    ·    {result}    ·    原速 1×",
              font=font(19), fill="#bbd9d4")
    draw.text((16, 865), "固定相机（上）    左腕、右腕相机（下）", font=font(19), fill="#ffffff")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp)/"label.png"
        canvas.save(png)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(source/row["video"]),
                        "-loop", "1", "-framerate", str(log["fps"]), "-i", str(png), "-filter_complex",
                        "[1:v][0:v]overlay=16:88:shortest=1",
                        "-c:v", "libx264", "-threads", "2", "-crf", "16", "-pix_fmt", "yuv420p",
                        "-r", str(log["fps"]), "-movflags", "+faststart", str(output)], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    label(args.source, args.seed, args.output)
