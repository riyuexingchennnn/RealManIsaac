"""Verify the 50-seed paired sorting evaluation and build its report table."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def failure_stage(row):
    if row["success"]:
        return "success"
    if row.get("error"):
        return "runtime_error"
    if row["task_result"]["reason"] == "object_dropped":
        return "object_dropped"
    if not all(row["lifted"].values()):
        return "missed_assigned_lift"
    for side, x in (("left", -.1), ("right", .1)):
        obj = row["final_objects"][side]
        if any(abs(p-c)+r > g for p,c,r,g in zip(obj["position"], (x,.2,.825),
                                                  obj["half_extents"], (.055,.06,.025), strict=True)):
            return "outside_cell"
    return "release_retreat_or_stability"


def summarize(root):
    summary = {}
    for view in ("head", "rig"):
        path = root/view/"results.json"
        run = json.loads(path.read_text())
        rows = run["episodes"]
        if ([r["seed"] for r in rows] != list(range(20000, 20050))
                or run["task"] != "sort" or run["mode"] != "policy"
                or run.get("blackout_policy_rgb", False) or run["initial_distribution"] != "nominal"
                or run["camera_profile"] != "sort_rig" or run["success_rule"] != "assigned_pinched_lift_v2"
                or run["policy_plugin"] != "visual_bc_policy:create" or run["instruction_enabled"]
                or Path(run["policy_checkpoint"]).name != view+".npz"):
            raise ValueError(f"Wrong evaluation conditions in {path}")
        for row in rows:
            if row["smoke_step_limit"] is not None or (not row["error"] and
                    (not (row["task_result"]["terminated"] or row["task_result"]["truncated"])
                     or row["success"] != row["task_result"]["success"])):
                raise ValueError(f"Incomplete rollout {row['seed']} in {path}")
        counts = Counter(failure_stage(r) for r in rows)
        samples = {str(r["seed"]): {"result": failure_stage(r), "trajectory": r["trajectory_file"]}
                   for r in rows if "trajectory_file" in r}
        if any(not (path.parent/s["trajectory"]).is_file() for s in samples.values()):
            raise FileNotFoundError(f"Missing reference trajectory in {path}")
        n = len(rows)
        summary[view] = {"success": counts["success"], "n": n, "rate": counts["success"]/n,
                         "termination": dict(Counter(r["task_result"]["reason"] if r["task_result"] else "error" for r in rows)),
                         "failure_stages": {k: v for k,v in counts.items() if k != "success"},
                         "reference_episodes": samples}
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--latex", type=Path)
    args = p.parse_args()
    stats = summarize(args.root)
    (args.root/"summary.json").write_text(json.dumps(stats, indent=2)+"\n")
    fields = ["策略输入", "成功", "测试", "超时", "掉落", "成功率"]
    rows = []
    for key, label in (("head", "固定俯视"), ("rig", "固定俯视和双腕")):
        s = stats[key]
        rows.append([label, s["success"], s["n"], s["termination"].get("timeout",0),
                     s["termination"].get("object_dropped",0), f'{100*s["rate"]:.1f}%'])
    with (args.root/"comparison.csv").open("w",newline="") as f:
        csv.writer(f).writerows([fields, *rows])
    if args.latex:
        header = [r"\begin{table}[!htbp]\centering\zihao{5}",
                  r"\caption{基础视觉行为克隆的闭环结果。两种策略使用相同的 50 个起点。}",
                  r"\begin{tabular}{@{}lrrrrr@{}}\toprule", " & ".join(fields)+r" \\ \midrule"]
        records = [" & ".join(str(x).replace("%",r"\%") for x in row)+r" \\" for row in rows]
        args.latex.write_text("\n".join(header + records + [r"\bottomrule\end{tabular}\end{table}", ""]))
