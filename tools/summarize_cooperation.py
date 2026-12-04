"""Check paired episode coverage, task events and evaluation conditions, then export the paper table."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cooperative_tasks import TASKS

TABLE_ROWS = {"visual_bc": "逐任务视觉行为克隆", "smolvla": "SmolVLA", "no_language": "SmolVLA w/o Language",
              "visual_bc_outer": "逐任务视觉行为克隆（外缘）", "outer": "SmolVLA（外缘）"}
EVENTS = {"air_handoff": "right_received", "tray_carry": "both_carried", "hold_fill": "filled_aloft"}


def summarize(root):
    stats = {}
    checkpoints = {}
    outcomes = {}
    for group in TABLE_ROWS:
        stats[group] = {}
        for index, task in enumerate(TASKS):
            source = root/group/task/"results.json"
            record = json.loads(source.read_text())
            rows = record["episodes"]
            outer = group in ("outer", "visual_bc_outer")
            baseline = group.startswith("visual_bc")
            first = (61000 if outer else 51000) + index*100
            n = 5 if outer else 20
            if ([r["seed"] for r in rows] != list(range(first, first+n)) or record["task"] != task
                    or record["instruction"] != TASKS[task].instruction or record["mode"] != "policy"
                    or record["instruction_enabled"] != (group != "no_language")
                    or record["distribution"] != ("outer" if outer else "nominal")
                    or record["camera"] != "head+left_wrist+right_wrist" or record["fps"] != 5):
                raise ValueError(f"Invalid evaluation conditions in {source}")
            key = task if baseline else "smolvla"
            checkpoint = record["checkpoint"]
            if not checkpoint or checkpoints.setdefault(key, checkpoint) != checkpoint:
                raise ValueError(f"Inconsistent checkpoint in {source}")
            if baseline and (record.get("policy_type") != "single_task_visual_bc" or Path(checkpoint).stem != task):
                raise ValueError(f"Expected task-specific BC in {source}")
            outcomes[group, task] = [r["success"] for r in rows]
            for row in rows:
                if (row["success"] != (row["reason"] == "success")
                        or row["reason"] not in ("timeout", "success", "object_dropped")
                        or row["success"] and EVENTS[task] not in row["events"]):
                    raise ValueError(f"Invalid termination record, see {source}")
            stats[group][task] = {"success": sum(r["success"] for r in rows), "n": n,
                                  "reasons": dict(Counter(r["reason"] for r in rows)),
                                  "events": dict(Counter(ev for r in rows for ev in r["events"])),
                                  "source": str(source.relative_to(root))}
    paired = {}
    for condition, generalist, baseline in [("nominal", "smolvla", "visual_bc"), ("outer", "outer", "visual_bc_outer")]:
        paired[condition] = {}
        for task in TASKS:
            counts = dict.fromkeys(("both", "smolvla_only", "visual_bc_only", "neither"), 0)
            for smol, bc in zip(outcomes[generalist, task], outcomes[baseline, task], strict=True):
                counts[("neither", "visual_bc_only", "smolvla_only", "both")[2 * int(smol) + int(bc)]] += 1
            paired[condition][task] = counts
    macro = {group: sum(cell["success"]/cell["n"] for cell in cells.values())/len(cells)
             for group, cells in stats.items()}
    payload = {"groups": stats, "macro_success_rate": macro, "paired_outcomes": paired,
               "smolvla_checkpoint": checkpoints.pop("smolvla"), "single_task_checkpoints": checkpoints}
    with (root/"comparison.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(["方法", "交接", "搬运", "装填", "平均成功率"])
        for group, label in TABLE_ROWS.items():
            cells = stats[group].values()
            rates = [100*r["success"]/r["n"] for r in cells]
            writer.writerow([label, *[f'{r["success"]}/{r["n"]} ({p:.1f}%)' for r,p in zip(cells,rates)],
                             f"{sum(rates)/len(rates):.1f}%"])
    (root/"summary.json").write_text(json.dumps(payload, indent=2)+"\n")
    return stats


def write_latex(stats, output):
    lines = [r"\begin{table}[!htbp]\centering\zihao{5}\setlength{\tabcolsep}{4pt}",
             r"\caption{进阶闭环成功率。上组每项 20 个同分布起点，下组每项 5 个外缘起点。组内逐种子配对，宏平均按任务等权。}\label{tab:cooperation}",
             r"\begin{tabular}{@{}lrrrr@{}}\toprule",
             r"方法 & 空中交接 & 共同搬运 & 悬持装填 & 宏平均 \\ \midrule"]
    for group, method in TABLE_ROWS.items():
        if group == "visual_bc_outer":
            lines.append(r"\midrule")
        cells = [stats[group][task] for task in TASKS]
        rates = [100 * c["success"] / c["n"] for c in cells]
        values = [f"{r:.0f}"+r"\%"+f" ({c['success']}/{c['n']})" for r, c in zip(rates, cells)]
        lines.append(" & ".join([method, *values, f"{sum(rates)/3:.1f}"+r"\%"]) + r" \\")
    output.write_text("\n".join([*lines, r"\bottomrule\end{tabular}\end{table}", ""]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, default=Path("results/cooperation"), nargs="?")
    p.add_argument("--latex", type=Path, help="Write the matching LaTeX comparison table")
    args = p.parse_args()
    stats = summarize(args.root)
    if args.latex:
        write_latex(stats, args.latex)
