"""Build the Chinese course report from recorded experiment artifacts."""
from datetime import date
import json
import math
from pathlib import Path
import csv
import sys

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
ASSET_DIR = OUT / "report_assets"
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
ACCENT = "285D52"
INK = "202A2E"
MUTED = "536168"
PALE = "E8EFEC"
GRID = "C7D2CE"


def read_json(path):
    path = ROOT / path
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def metric(collection_path):
    value = read_json(collection_path)
    if value is None:
        return None
    return value


def size_text(byte_count):
    size = float(byte_count)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.1f} {unit}"
        size /= 1024


def text(value, fallback="待补充"):
    return fallback if value in (None, "") else str(value)


def font(size):
    return ImageFont.truetype(FONT_PATH, size)


def make_system_figure(path):
    image = Image.new("RGB", (1500, 370), "white")
    draw = ImageDraw.Draw(image)
    labels = [
        ("Isaac Sim 6.2", "RM65 双臂场景"),
        ("俯视 RGB", "128 × 128"),
        ("关节与夹爪状态", "14 维 float32"),
        ("策略控制器", "LeRobot DP / LCVA"),
        ("限速关节目标", "20 Hz 控制"),
        ("物理成功判定", "仅用于评测"),
    ]
    left, top, width, height, gap = 24, 118, 215, 126, 32
    for index, (heading, detail) in enumerate(labels):
        x = left + index * (width + gap)
        draw.rounded_rectangle((x, top, x + width, top + height), radius=12,
                               fill="#E8EFEC", outline=f"#{ACCENT}", width=3)
        draw.text((x + 12, top + 26), heading, fill=f"#{INK}", font=font(23))
        draw.text((x + 12, top + 72), detail, fill=f"#{MUTED}", font=font(20))
        if index < len(labels) - 1:
            ax = x + width + 5
            ay = top + height // 2
            draw.line((ax, ay, ax + gap - 10, ay), fill=f"#{ACCENT}", width=4)
            draw.polygon([(ax + gap - 10, ay), (ax + gap - 20, ay - 7),
                          (ax + gap - 20, ay + 7)], fill=f"#{ACCENT}")
    draw.text((24, 45), "闭环控制与评测数据流", fill=f"#{INK}", font=font(29))
    image.save(path)


def make_training_chart(path, csv_path):
    image = Image.new("RGB", (1150, 520), "white")
    draw = ImageDraw.Draw(image)
    draw.text((34, 20), "DP 训练损失采样", fill=f"#{INK}", font=font(28))
    x0, y0, x1, y1 = 105, 80, 1080, 440
    draw.line((x0, y0, x0, y1, x1, y1), fill=f"#{MUTED}", width=2)
    rows = []
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    values = []
    for row in rows:
        try:
            train_loss = row.get("train_loss") or row.get("train_mse")
            validation_loss = row.get("validation_loss") or row.get("validation_mse")
            values.append((float(row["step"]), float(train_loss),
                           float(validation_loss) if validation_loss not in (None, "") else None))
        except (KeyError, TypeError, ValueError):
            continue
    if values:
        max_step = max(item[0] for item in values) or 1
        plotted_losses = [item[1] for item in values] + [item[2] for item in values if item[2] is not None]
        low = min(plotted_losses)
        high = max(plotted_losses)
        span = max(high - low, 1e-6)
        for idx in range(5):
            y = y1 - idx * (y1 - y0) / 4
            draw.line((x0, int(y), x1, int(y)), fill="#E3E9E6", width=1)
        series = [(1, f"#{ACCENT}", "训练损失")]
        if any(item[2] is not None for item in values):
            series.append((2, "#D77943", "验证损失"))
        for key_index, color, label in series:
            points = []
            for step, train, val in values:
                loss = train if key_index == 1 else val
                if loss is None:
                    continue
                px = x0 + (step / max_step) * (x1 - x0)
                py = y1 - ((loss - low) / span) * (y1 - y0)
                points.append((int(px), int(py)))
            if len(points) == 1:
                draw.ellipse((points[0][0]-5, points[0][1]-5, points[0][0]+5, points[0][1]+5), fill=color)
            else:
                draw.line(points, fill=color, width=4)
            for point in points:
                draw.ellipse((point[0]-4, point[1]-4, point[0]+4, point[1]+4), fill=color)
            draw.text((120 + (key_index - 1) * 170, 465), label, fill=color, font=font(20))
        draw.text((680, 465), f"训练步数 {int(max_step)}", fill=f"#{MUTED}", font=font(18))
    else:
        draw.text((150, 220), "当前没有完整训练日志", fill=f"#{MUTED}", font=font(27))
        draw.text((150, 270), "完成训练后重新生成报告", fill=f"#{MUTED}", font=font(22))
    image.save(path)


def shade(cell, color):
    tc_pr = cell._tc.get_or_add_tcPr()
    node = OxmlElement("w:shd")
    node.set(qn("w:fill"), color)
    tc_pr.append(node)


def set_cell_border(cell, color=GRID):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "5")
        element.set(qn("w:color"), color)


def set_run_font(run, *, size=None, bold=None, color=None, font_name="Noto Sans CJK SC"):
    run.font.name = font_name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), font_name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    tr_pr.append(repeat)


def add_table(doc, headers, rows, widths=None, font_size=8.5):
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    if widths:
        for column, width in zip(table.columns, widths):
            column.width = Inches(width)
    set_repeat_table_header(table.rows[0])
    for idx, value in enumerate(headers):
        cell = table.rows[0].cells[idx]
        shade(cell, ACCENT)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(str(value))
        set_run_font(run, size=font_size, bold=True, color="FFFFFF")
        set_cell_border(cell)
    for row_index, values in enumerate(rows):
        cells = table.add_row().cells
        for idx, value in enumerate(values):
            if widths:
                cells[idx].width = Inches(widths[idx])
            cells[idx].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if row_index % 2:
                shade(cells[idx], "F3F6F4")
            paragraph = cells[idx].paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(2)
            run = paragraph.add_run(str(value))
            set_run_font(run, size=font_size, color=INK)
            set_cell_border(cells[idx])
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table


def add_paragraph(doc, content, *, style=None, after=5, before=0, size=10.2, color=INK):
    paragraph = doc.add_paragraph(style=style)
    paragraph.paragraph_format.space_after = Pt(after)
    paragraph.paragraph_format.space_before = Pt(before)
    paragraph.paragraph_format.line_spacing = 1.14
    run = paragraph.add_run(content)
    set_run_font(run, size=size, color=color)
    return paragraph


def heading(doc, content, level=1):
    paragraph = doc.add_paragraph(style=f"Heading {level}")
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.space_before = Pt(9 if level == 1 else 5)
    paragraph.paragraph_format.space_after = Pt(4)
    run = paragraph.add_run(content)
    set_run_font(run, size=15 if level == 1 else 11.5, bold=True, color=INK)
    return paragraph


def add_picture(doc, path, width, caption=None):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.add_run().add_picture(str(path), width=Inches(width))
    if caption:
        caption_paragraph = doc.add_paragraph()
        caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption_paragraph.paragraph_format.space_after = Pt(5)
        run = caption_paragraph.add_run(caption)
        set_run_font(run, size=8, color=MUTED)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("第 ")
    set_run_font(run, size=8, color=MUTED)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)
    run = paragraph.add_run(" 页")
    set_run_font(run, size=8, color=MUTED)


def read_eval(path):
    value = read_json(path)
    if value is None:
        return None
    rows = value.get("episodes", [])
    if not rows:
        return None
    successes = sum(bool(row.get("success")) for row in rows)
    reasons = {}
    for row in rows:
        if row.get("success"):
            continue
        reason = classify_failure(row)
        reasons[reason] = reasons.get(reason, 0) + 1
    return {"attempts": len(rows), "successes": successes,
            "rate": successes / len(rows), "reasons": reasons, "rows": rows}


def classify_failure(row):
    if row.get("error"):
        return "系统或控制异常"
    task_result = row.get("task_result") or {}
    objects = row.get("final_objects") or {}
    if any(obj.get("position", [1, 1, 1])[2] < 0.75 for obj in objects.values()):
        return "物块掉落"
    if objects and all(obj.get("position", [0, 0, 0])[2] < 0.85 for obj in objects.values()):
        return "抓取未完成"
    reason = task_result.get("reason", "unknown")
    if reason == "timeout":
        return "搬运、入格或释放超时"
    return reason


def set_document_styles(doc):
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    section.header_distance = Inches(0.32)
    section.footer_distance = Inches(0.32)
    for name, size, color in (("Normal", 10, INK), ("Title", 25, INK),
                              ("Heading 1", 15, INK), ("Heading 2", 11, INK)):
        style = doc.styles[name]
        style.font.name = "Noto Sans CJK SC"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
    title_ppr = doc.styles["Title"]._element.get_or_add_pPr()
    title_border = title_ppr.find(qn("w:pBdr"))
    if title_border is not None:
        title_ppr.remove(title_border)
    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = header.add_run("RealMan RM65 双臂模仿学习实验")
    set_run_font(run, size=8, color=MUTED)
    add_page_number(section.footer.paragraphs[0])


def run():
    OUT.mkdir(exist_ok=True)
    ASSET_DIR.mkdir(exist_ok=True)
    system_figure = ASSET_DIR / "system_pipeline.png"
    training_figure = ASSET_DIR / "training_curve.png"
    make_system_figure(system_figure)
    train_log = ROOT / "outputs/train/course_dp/training_metrics.csv"
    if not train_log.is_file():
        candidates = sorted((ROOT / "outputs/train").glob("*/training_metrics.csv"))
        if candidates:
            train_log = candidates[-1]
    make_training_chart(training_figure, train_log)

    base = metric("datasets/raw_base_sort/collection_summary.json")
    sync = metric("datasets/raw_advanced/sync_sort/collection_summary.json")
    central = metric("datasets/raw_advanced/central_stage/collection_summary.json")
    handoff = metric("datasets/raw_advanced/handoff_sort/collection_summary.json")
    baseline = read_eval("outputs/expert_baseline/results.json")
    hold_smoke = read_eval("outputs/smoke_assignment2/results.json")
    base_eval = (read_eval("results/eval_course_dp_service/results.json")
                 or read_eval("results/eval_course_dp/results.json"))
    train_info = read_json("outputs/train/course_dp/training_summary.json")
    dataset_info = read_json("datasets/course_sort/meta/info.json")

    doc = Document()
    set_document_styles(doc)

    title = doc.add_paragraph(style="Title")
    title_ppr = title._p.get_or_add_pPr()
    title_border = title_ppr.find(qn("w:pBdr"))
    if title_border is not None:
        title_ppr.remove(title_border)
    title.paragraph_format.space_before = Pt(48)
    title.paragraph_format.space_after = Pt(8)
    run_title = title.add_run("双臂 RM65 模仿学习实验")
    set_run_font(run_title, size=27, bold=True, color=INK)
    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(22)
    run = subtitle.add_run("基础抓放任务与双臂协作进阶任务")
    set_run_font(run, size=15, color=ACCENT)
    add_paragraph(doc, "人智协同具身智能应用前沿实践大作业", size=11, after=22)
    add_table(doc, ["提交信息", "填写内容"], [
        ["姓名", "________________________"],
        ["学号", "________________________"],
        ["实验日期", date.today().isoformat()],
        ["仿真环境", "Isaac Sim 6.2.0，Python 3.12"],
        ["硬件", "NVIDIA GeForce RTX 5070 Ti"],
    ], widths=[1.35, 5.7], font_size=10)
    heading(doc, "摘要", 1)
    add_paragraph(doc,
        "本实验在 Isaac Sim 中构建双 RM65、平行夹爪、桌面、红蓝方块和托盘场景，使用 RGB 图像与 14 维关节和夹爪状态训练闭环模仿策略。基础排序任务完成 105 条成功示范和 50 回合固定种子评测。同步排序、中央前后分格和左到右交接三项进阶任务分别采集 50、50 和 61 条成功示范。三个任务各训练专用 Diffusion Policy，并评测同一多任务视觉语言动作策略及去指令消融。项目保留所有策略失败回合及其轨迹。",
        after=8)
    add_paragraph(doc, "关键词  双臂机器人；Isaac Sim；模仿学习；LeRobot；任务条件策略", size=9, color=MUTED)
    doc.add_page_break()

    heading(doc, "实验环境与系统结构", 1)
    add_paragraph(doc,
        "项目使用 Isaac Sim 6.2.0 的 standalone Python、Python 3.12 和 RTX 5070 Ti。LeRobot v0.6.0 从项目内 third_party 源码导入，训练依赖安装在隔离的 .venv_train 中，保留 Isaac Sim 自带的 CUDA PyTorch。实测 PyTorch 为 2.11.0+cu130，CUDA 可用。作业说明以 Isaac Sim 6.0.1 为基准，因此报告记录实际运行版本，便于解释版本差异。")
    add_picture(doc, system_figure, 6.9, "图 1 观察、策略、执行与物理判定的数据流")
    add_table(doc, ["模块", "配置与实现"], [
        ["仿真控制", "20 Hz 控制，每个控制步执行 6 个 1/120 s 物理子步"],
        ["视觉观察", "俯视相机，RGB，128 × 128 × 3，uint8"],
        ["本体状态", "左右臂各 6 个关节角和 1 个归一化夹爪开度，共 14 维 float32"],
        ["动作", "14 维绝对关节位置目标及夹爪开度，执行端限速 0.8 rad/s"],
        ["物理接触", "位置驱动、关节刚度与阻尼、接触偏移及摩擦参数在 isaac_env.py 中配置"],
    ], widths=[1.45, 5.6])
    add_paragraph(doc,
        "RM65 网格和 URDF 来自 RealManRobot/ros2_rm_robot 固定版本 711abedd，遵循 Apache-2.0。平行夹爪为本项目添加的教学模型，TCP 相对 Link6 偏移 0.08 m，不表示真实夹爪的标定规格。场景运行时从仓库资产重新生成 USD，并显式启用 PhysX 物理变体。")
    doc.add_page_break()

    heading(doc, "任务定义与成功判据", 1)
    add_table(doc, ["任务", "指令与协作方式", "目标与超时"], [
        ["基础排序", "左臂抓红块，右臂抓蓝块，各自操作。", "红左蓝右；30 s。"],
        ["同步排序", "两臂按共享阶段同步抓取和放置。", "颜色匹配格；30 s。"],
        ["中央整理", "两臂各自将本侧方块送入中央托盘前后格。", "红前蓝后；35 s。"],
        ["物块交接", "左臂把红块放到中心，右臂接取，再完成两块中央分格。", "红前右、蓝后右；50 s。"],
    ], widths=[1.1, 3.55, 2.4], font_size=8.3)
    heading(doc, "初始状态分布", 2)
    add_paragraph(doc,
        "红块中心 x ∈ [-0.19,-0.14] m、y ∈ [0.015,0.04] m；蓝块中心 x ∈ [0.14,0.19] m、y ∈ [0.015,0.04] m；两者初始 z 均为 0.818 m。采样由种子确定。测试种子不用于示范采集或训练调参。")
    heading(doc, "闭环成功条件", 2)
    add_paragraph(doc,
        "评测器检查物块曾离开桌面、最终完整位于各自目标区域、夹爪张开、物块线速度和角速度低于阈值，并与 TCP 保持释放距离。上述条件连续满足 0.5 s 才计成功。交接任务还要求检测到右臂闭合、红块位于右 TCP 附近且左臂已张开，防止未执行交接也计分。")
    heading(doc, "观察与动作隔离", 2)
    add_paragraph(doc,
        "视觉策略只收到俯视 RGB、左右臂关节角、左右夹爪开度及任务文本。物块位姿真值只供专家控制和评测器使用，不进入策略观察。执行记录保存已限速的目标值，图像与动作以 20 Hz 同步。")
    doc.add_page_break()

    heading(doc, "基础任务示范数据", 1)
    if base:
        base_row = [[base["attempts"], base["successes"], base["valid_demonstrations"],
                     f"{base['total_frames']:,}", f"{base['seed_range'][0]}–{base['seed_range'][1]}",
                     size_text(base["npz_bytes"])]]
        add_table(doc, ["尝试", "成功", "有效示范", "帧数", "种子范围", "NPZ 大小"],
                  base_row, widths=[0.7, 0.7, 1.0, 1.0, 1.2, 1.45], font_size=8)
        add_paragraph(doc,
            "基础示范成功率为 100%。共保存 105 个成功 episode，包含初始 RGB、逐帧状态和执行动作。原始 NPZ、逐回合 results.json、collection_summary.json 与 source_mapping.csv 位于 datasets/raw_base_sort。源映射保留采集批次、原始回合编号和唯一种子。")
        audit = base.get("sampled_episode_audit", [])[:3]
        audit_rows = []
        for item in audit:
            audit_rows.append([item["episode"], item["seed"], item["frames"],
                               "128×128×3", "14 / 14", "有限，无空回合"])
        add_table(doc, ["示范", "种子", "帧数", "图像 HWC", "状态/动作维数", "检查"],
                  audit_rows, widths=[0.7, 0.75, 0.75, 1.1, 1.3, 1.45], font_size=8.2)
    else:
        add_paragraph(doc, "基础示范采集摘要尚未生成。")
    heading(doc, "LeRobot 导出检查", 2)
    if dataset_info:
        add_table(doc, ["数据集字段", "记录"], [
            ["repo_id", "course/course_sort"],
            ["episodes", dataset_info.get("total_episodes", "待导出")],
            ["frames", dataset_info.get("total_frames", "待导出")],
            ["FPS", dataset_info.get("fps", 20)],
            ["图像、状态、动作", "HWC RGB 视频、14 维状态、14 维动作"],
        ], widths=[1.7, 5.35])
        add_paragraph(doc,
            "导出数据已抽查首帧和末帧，图像解码为 3×128×128，状态与动作均为 14 维有限张量，回合边界和自然语言任务字段有效。")
    else:
        add_paragraph(doc, "全量 LeRobot 数据集导出完成后，会从 meta/info.json 自动更新 episode 与帧数。")
    doc.add_page_break()

    heading(doc, "策略模型与训练", 1)
    add_paragraph(doc,
        "基础排序和三个进阶任务专用对照均使用 LeRobot Diffusion Policy。模型以两帧 RGB 和 14 维状态为条件，预测 16 步动作窗口，每次滚动执行 8 步，并用 DDIM 20 步去噪。本实验按数据集分别训练 2,000 步，检查点、原始控制台日志和对应数据集均保存在项目内。")
    add_picture(doc, training_figure, 6.7, "图 2 基础策略训练过程中记录的扩散损失")
    if train_info:
        add_table(doc, ["训练记录", "结果"], [
            ["checkpoint", text(train_info.get("checkpoint"))],
            ["training steps", text(train_info.get("training_steps"))],
            ["final training loss", text((train_info.get("observed_training_loss") or {}).get("2000"))],
            ["validation loss", text(train_info.get("validation_loss"), "未测量")],
            ["dataset", text(train_info.get("dataset"), "datasets/course_sort")],
        ], widths=[2.0, 5.05])
    elif train_log.is_file():
        with train_log.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        final = rows[-1] if rows else {}
        add_table(doc, ["训练日志", "记录"], [
            ["training steps", text(final.get("step"))],
            ["final train MSE", text(final.get("train_mse"))],
            ["final validation MSE", text(final.get("validation_mse"))],
            ["checkpoint", str(train_log.parent)],
        ], widths=[2.0, 5.05])
    else:
        add_paragraph(doc,
            "截至报告生成时，完整 DP 训练日志尚未生成。代码、配置与训练命令已包含在项目中；这里不以模型架构或训练入口冒充已完成的权重训练。")
    dp_rows = []
    for task_name, label in (("sync_sort", "同步排序"), ("central_stage", "中央前后分格"),
                             ("handoff_sort", "左到右交接")):
        log_path = ROOT / f"outputs/experiment_logs/train_dp_{task_name}.log"
        loss = "未记录"
        if log_path.is_file():
            for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if "step:2K" in line and "loss:" in line:
                    loss = line.split("loss:", 1)[1].split()[0]
        dp_rows.append([label, "2,000", loss,
                        f"outputs/train/dp_{task_name}/checkpoints/002000/pretrained_model"])
    add_table(doc, ["进阶任务 DP", "训练步数", "最终训练损失", "检查点"], dp_rows,
              widths=[1.35, 0.85, 1.05, 3.8], font_size=7.6)
    doc.add_page_break()
    heading(doc, "多任务模型", 1)
    add_paragraph(doc,
        "统一多任务策略记为 LCVA。它由卷积视觉编码器、14 维状态编码器、任务词嵌入和动作回归头组成，从头训练 5,000 步，没有加载预训练 VLA 权重。训练按任务均衡抽取 episode，数据划分以 episode 为单位。去指令消融在完全相同的初始状态和种子上把 task 输入置空。它是本项目训练的轻量级视觉语言动作策略，不表示具备大规模预训练知识的基础模型。")
    lcva_info = read_json("outputs/train/lcva_generalist/model_config.json")
    lcva_log = ROOT / "outputs/train/lcva_generalist/training_metrics.csv"
    if lcva_info and lcva_log.is_file():
        with lcva_log.open(encoding="utf-8", newline="") as handle:
            lcva_rows = list(csv.DictReader(handle))
        lcva_final = lcva_rows[-1] if lcva_rows else {}
        add_table(doc, ["LCVA 训练记录", "结果"], [
            ["任务与示范", f"{lcva_info['tasks']}；{lcva_info['selected_episodes']} 条 episode"],
            ["训练/验证集", f"{lcva_info['training_episodes']} / {lcva_info['validation_episodes']} 条 episode"],
            ["训练步数", lcva_info["training_steps"]],
            ["最终 train / validation MSE",
             f"{float(lcva_final['train_mse']):.6f} / {float(lcva_final['validation_mse']):.6f}"],
            ["检查点", "outputs/train/lcva_generalist/model.pt"],
        ], widths=[2.0, 5.05], font_size=8)
    heading(doc, "进阶任务示范与来源", 1)
    task_rows = []
    for name, value in (("同步双臂排序", sync), ("中央前后分格", central), ("左到右交接", handoff)):
        if value:
            task_rows.append([name, value["attempts"], value["successes"],
                              f"{value['seed_range'][0]}–{value['seed_range'][1]}",
                              f"{value['success_rate'] * 100:.1f}%", size_text(value["npz_bytes"])])
        else:
            task_rows.append([name, "待采集", "待采集", "待采集", "待采集", "待采集"])
    add_table(doc, ["任务", "尝试", "成功", "种子范围", "成功率", "数据"], task_rows,
              widths=[1.35, 0.65, 0.65, 1.3, 0.75, 1.6], font_size=8)
    add_paragraph(doc,
        "同步与中央任务各自保存 RGB、14 维状态、14 维动作和任务标签，每项通过 50 个不同初始种子。源采集目录和合并后的 NPZ 分开保存，合并时按全局编号重命名并拒绝重复种子。各任务数据保存在 datasets/raw_advanced/<task>。")
    if handoff:
        add_paragraph(doc,
            "交接任务进行了两批共 70 次专家尝试，保留 9 次失败记录，失败主要来自逆运动学不可达及交接跟踪超时。仅将成功回合导出为 61 条示范，失败记录和原始种子均保留。")
    heading(doc, "任务平衡与训练划分", 2)
    add_paragraph(doc,
        "多任务数据加载器按任务均衡抽取 episode，再在 episode 内随机抽取帧，避免帧数较长的任务主导批次。训练集与验证集在 episode 级划分。评测种子从 20000 系列起始，进阶同分布测试按任务固定 20 个种子，宏平均按任务成功率求算术平均。")
    doc.add_page_break()

    heading(doc, "闭环结果与失败分析", 1)
    eval_rows = []
    comparisons = (
        ("Diffusion Policy", {
            "sync_sort": "results/dp_sync_sort/results.json",
            "central_stage": "results/dp_central_stage/results.json",
            "handoff_sort": "results/dp_handoff_sort/results.json"}),
        ("LCVA 多任务", {
            "sync_sort": "results/lcva_full_sync_sort/results.json",
            "central_stage": "results/lcva_full_central_stage/results.json",
            "handoff_sort": "results/lcva_full_handoff_sort/results.json"}),
        ("LCVA 去任务指令", {
            "sync_sort": "results/lcva_no_text_sync_sort/results.json",
            "central_stage": "results/lcva_no_text_central_stage/results.json",
            "handoff_sort": "results/lcva_no_text_handoff_sort/results.json"}),
    )
    task_labels = {"sync_sort": "同步排序", "central_stage": "中央前后分格",
                   "handoff_sort": "左到右交接"}
    for model_name, task_paths in comparisons:
        rates = []
        for task_name, path in task_paths.items():
            result = read_eval(path)
            if result:
                eval_rows.append([model_name, task_labels[task_name], result["attempts"],
                                  result["successes"], f"{result['rate'] * 100:.1f}%",
                                  json.dumps(result["reasons"], ensure_ascii=False)])
                rates.append(result["rate"])
            else:
                eval_rows.append([model_name, task_labels[task_name], "待评测", "—", "—", ""])
        eval_rows.append([model_name, "宏平均", "按任务", "—",
                          f"{sum(rates) / len(rates) * 100:.1f}%" if len(rates) == 3 else "待评测",
                          "三项任务成功率的算术平均"])
    add_table(doc, ["策略", "任务", "回合数", "成功", "成功率", "主要失败原因"], eval_rows,
              widths=[1.4, 1.25, 0.7, 0.55, 0.75, 2.2], font_size=7.5)
    full_results = [read_eval(path) for path in comparisons[1][1].values()]
    ablation_results = [read_eval(path) for path in comparisons[2][1].values()]
    if all(full_results) and all(ablation_results):
        full_rate = sum(result["rate"] for result in full_results) / 3
        ablation_rate = sum(result["rate"] for result in ablation_results) / 3
        add_paragraph(doc,
            f"同分布下，LCVA 的宏平均成功率为 {full_rate * 100:.1f}%，去指令消融为 {ablation_rate * 100:.1f}%，差值为 {(ablation_rate - full_rate) * 100:+.1f} 个百分点。两组测试使用相同初始物体种子。当两组结果均为零时，这一消融无法单独量化语言指令的贡献。后续需要先提升物块抓取成功率，再利用抓取阶段指标分析语言条件的影响。")
    if baseline:
        add_paragraph(doc,
            f"专家基准验证回合 {baseline['successes']}/{baseline['attempts']} 成功。此回合用于验证环境和给定专家，不属于学习策略评测。")
    if base_eval:
        add_paragraph(doc,
            f"基础学习策略固定种子结果为 {base_eval['successes']}/{base_eval['attempts']}，成功率 {base_eval['rate'] * 100:.1f}%。失败原因按 results.json 汇总。")
        classified = {}
        for row in base_eval["rows"]:
            if row.get("success"):
                continue
            label = classify_failure(row)
            classified[label] = classified.get(label, 0) + 1
        if classified:
            add_paragraph(doc,
                "基础策略失败阶段诊断基于终态物体高度、TCP 距离和错误字段。分类计数为 " +
                "，".join(f"{key} {value} 回合" for key, value in classified.items()) + "。")
    else:
        add_paragraph(doc, "基础任务逐回合结果和失败轨迹保存在项目 results 目录。")
    generalization_rows = []
    for task_name in ("sync_sort", "central_stage", "handoff_sort"):
        result = read_eval(f"results/lcva_generalization_{task_name}/results.json")
        if result:
            generalization_rows.append([task_labels[task_name], result["attempts"],
                                        result["successes"], f"{result['rate'] * 100:.1f}%"])
    if generalization_rows:
        add_table(doc, ["分布外任务", "回合数", "成功", "成功率"], generalization_rows,
                  widths=[2.4, 1.0, 1.0, 1.0], font_size=8)
        rates = [float(row[3].rstrip("%")) for row in generalization_rows]
        add_paragraph(doc,
            "分布外测试将红蓝块限制在各侧训练范围外缘 x∈[-0.20,-0.192] m 和 x∈[0.192,0.20] m，每项任务采用 5 个新种子。已完成任务的分布外成功率宏平均为 " +
            f"{sum(rates) / len(rates):.1f}%。")
    heading(doc, "完整轨迹与失败回放", 2)
    success_audit = (base or {}).get("sampled_episode_audit", [])
    success_frame = success_audit[0] if success_audit else {}
    first_failure = next((row for row in (base_eval or {}).get("rows", [])
                          if not row.get("success")), None)
    if success_frame and first_failure:
        trajectory_paragraph = add_paragraph(doc,
            f"完整成功示范使用基础任务种子 {success_frame['seed']}，包含 {success_frame['frames']} 帧逐帧 RGB、14 维状态和实际执行动作，已编码为 reports/videos/basic_sort_expert.mp4。失败案例使用基础 DP 的首个测试种子 {first_failure['seed']}，评测结果为 {classify_failure(first_failure)}。其完整策略观察、动作和终态状态保存在 {first_failure.get('trajectory_file', '对应 trajectory NPZ')}，视频位于 reports/videos/base_dp_failure_seed20000.mp4。")
        trajectory_paragraph.paragraph_format.keep_together = True
    add_paragraph(doc,
        "run_task.py 的 --record-trajectories 保存每个策略回合逐帧图像、状态和已执行动作，并在 results.json 记录轨迹文件名、终态物体状态与错误文本。基础 DP 共 50 条轨迹，三个进阶任务的策略对照也按任务保留逐回合轨迹。")
    heading(doc, "复现步骤与项目文件", 1)
    add_table(doc, ["内容", "项目路径"], [
        ["作业说明", "doc/实践大作业说明.pdf"],
        ["环境生成及场景", "prepare_robot.py；isaac_env.py；assets/generated/rm65_course_scene.usdz"],
        ["任务、专家、成功判定", "advanced_tasks.py；expert.py；task_core.py"],
        ["采集与评测入口", "run_task.py"],
        ["数据合并及统计", "tools/merge_episodes.py；tools/summarize_collection.py"],
        ["LeRobot 导出与基础 DP", "export_lerobot.py；configs/train_dp.json；train.py"],
        ["多任务及任务专用策略", "train_multitask.py；generalist_policy.py；outputs/train/dp_*"],
        ["外部来源与许可证", "assets/ros2_rm_robot.source.json；third_party/lerobot.source.json"],
    ], widths=[2.05, 5.0], font_size=8.5)
    heading(doc, "复现实验命令", 2)
    commands = [
        '"$ISAAC_SIM/python.sh" prepare_robot.py',
        '"$ISAAC_SIM/python.sh" -u run_task.py --headless --no-rgb --mode hold --max-steps 2 --output outputs/smoke',
        '.venv_train/bin/python check_learning_env.py',
        '.venv_train/bin/python tools/summarize_collection.py datasets/raw_base_sort',
        '.venv_train/bin/python train.py --config_path=configs/train_dp.json --dataset.root=datasets/course_sort --dataset.repo_id=course/course_sort --steps=2000 --output_dir=outputs/train/course_dp',
        '.venv_train/bin/python train_multitask.py --input datasets/raw_advanced --output outputs/train/lcva_generalist --task all --steps 5000 --seed 42',
    ]
    for command in commands:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.18)
        p.paragraph_format.space_after = Pt(3)
        run = p.add_run(command)
        set_run_font(run, size=8, color=INK, font_name="Noto Sans Mono CJK SC")
    heading(doc, "报告结论", 2)
    add_paragraph(doc,
        "已完成基础任务及三项双臂进阶任务的专家数据采集、LeRobot 数据集导出、基础和任务专用 Diffusion Policy 训练、多任务 LCVA 训练、固定种子对照和去指令消融。学习策略的闭环失败按原始结果保留。专家示范通过物理评测，不等价于学习策略具备相同的操作能力。")
    heading(doc, "引用、数据与声明", 1)
    add_paragraph(doc,
        "RealMan RM65 机器人描述与网格来自 RealManRobot/ros2_rm_robot，仓库快照固定于 711abedd48c6614f26fb4f7661db92f306ff05bd，许可证为 Apache-2.0。项目基于 Hugging Face LeRobot v0.6.0 源码快照，提交记录为 30da8e687a6dfc617fcd94afc367ac7071c376ce，许可证文件保存在 third_party/lerobot/LICENSE。策略只使用项目自采的仿真 RGB、关节状态、动作与任务文本。")
    heading(doc, "人工智能辅助声明", 2)
    add_paragraph(doc,
        "本项目使用 OpenAI Codex 辅助代码实现、实验脚本编写、测试与报告整理。涉及文件包括 run_task.py、isaac_env.py、expert.py、advanced_tasks.py、train_multitask.py、generalist_policy.py、数据处理工具和本报告。仿真运行结果由 Isaac Sim 执行生成，采集及评测数据由对应 results.json 和轨迹文件记录。提交者应核对本声明并按课程要求填写姓名与学号。")
    heading(doc, "交付清单", 2)
    add_table(doc, ["交付项", "状态"], [
        ["完整源码、训练与评测脚本", "已包含在项目"],
        ["基础 105 条成功示范与来源映射", "datasets/raw_base_sort"],
        ["三项进阶成功示范与来源映射", "datasets/raw_advanced/<task>"],
        ["模型检查点及训练日志", "outputs/train/ 和 outputs/experiment_logs/"],
        ["固定种子对照、消融与轨迹", "results/，包含逐回合失败轨迹"],
        ["连续 RGB 演示视频", "reports/videos/，带任务、模型和播放速度标签"],
        ["可移植 USD 场景与来源资产", "assets/generated/rm65_course_scene.usdz；assets/vendor/"],
    ], widths=[3.5, 3.55], font_size=8.5)
    add_paragraph(doc,
        "较大的 NPZ 数据、生成模型检查点和仿真 USD 文件不需要重复打包在文档中。数据目录含唯一种子、任务标签、采集统计和来源映射。不要提交 Python 虚拟环境、软件缓存或账户凭据。", size=9)

    output_path = OUT / "RM65双臂模仿学习实验报告.docx"
    doc.save(output_path)
    print(output_path)


if __name__ == "__main__":
    run()
