"""Build a task-level summary of saved policy evaluation results."""
import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "sync_sort": ("synchronized sorting", 30000),
    "central_stage": ("central tray staging", 30100),
    "handoff_sort": ("left-to-right handoff", 30200),
}
COMPARISONS = {
    "task_diffusion_policy": {
        "checkpoint": "outputs/train/dp_{task}/checkpoints/002000/pretrained_model",
        "result": "results/dp_{task}/results.json",
        "distribution": "nominal",
    },
    "lcva_generalist": {
        "checkpoint": "outputs/train/lcva_generalist/model.pt",
        "result": "results/lcva_full_{task}/results.json",
        "distribution": "nominal",
    },
    "lcva_no_task_text": {
        "checkpoint": "outputs/train/lcva_generalist/model.pt",
        "result": "results/lcva_no_text_{task}/results.json",
        "distribution": "nominal",
    },
    "lcva_generalization": {
        "checkpoint": "outputs/train/lcva_generalist/model.pt",
        "result": "results/lcva_generalization_{task}/results.json",
        "distribution": "outer",
    },
}
FIELDS = (
    "strategy", "evaluation", "task", "episodes", "successes", "success_rate",
    "macro_average", "seed_range", "distribution", "instruction_enabled",
    "checkpoint", "failure_reasons",
)


def result_row(strategy, evaluation, task, result, *, distribution, checkpoint):
    episodes = result["episodes"]
    seeds = [int(row["seed"]) for row in episodes]
    successes = sum(bool(row["success"]) for row in episodes)
    reasons = {}
    for row in episodes:
        if row["success"]:
            continue
        task_result = row.get("task_result") or {}
        reason = task_result.get("reason") or row.get("error") or "unknown"
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "strategy": strategy,
        "evaluation": evaluation,
        "task": task,
        "episodes": len(episodes),
        "successes": successes,
        "success_rate": f"{100 * successes / len(episodes):.1f}%" if episodes else "0.0%",
        "macro_average": "",
        "seed_range": f"{min(seeds)}-{max(seeds)}" if seeds else "",
        "distribution": distribution,
        "instruction_enabled": result.get("instruction_enabled", "not applicable"),
        "checkpoint": checkpoint,
        "failure_reasons": json.dumps(reasons, ensure_ascii=False, sort_keys=True),
    }


def build_summary():
    rows = []
    base_path = ROOT / "results/eval_course_dp_service/results.json"
    base = json.loads(base_path.read_text(encoding="utf-8"))
    rows.append(result_row(
        "course_diffusion_policy", "fixed_seed_test", "sort", base,
        distribution="nominal",
        checkpoint="outputs/train/course_dp/checkpoints/002000/pretrained_model",
    ))

    for strategy, specification in COMPARISONS.items():
        task_rows = []
        for task, (task_label, _) in TASKS.items():
            result_path = ROOT / specification["result"].format(task=task)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            row = result_row(
                strategy, "generalization" if specification["distribution"] == "outer"
                else "matched_seed_ablation" if strategy == "lcva_no_task_text"
                else "matched_seed_comparison",
                task_label, result,
                distribution=specification["distribution"],
                checkpoint=specification["checkpoint"].format(task=task),
            )
            rows.append(row)
            task_rows.append(row)
        rates = [int(row["successes"]) / int(row["episodes"]) for row in task_rows]
        rows.append({
            "strategy": strategy,
            "evaluation": "macro_average",
            "task": "three advanced tasks",
            "episodes": sum(int(row["episodes"]) for row in task_rows),
            "successes": sum(int(row["successes"]) for row in task_rows),
            "success_rate": "",
            "macro_average": f"{100 * sum(rates) / len(rates):.1f}%",
            "seed_range": "",
            "distribution": specification["distribution"],
            "instruction_enabled": "false" if strategy == "lcva_no_task_text" else "true",
            "checkpoint": specification["checkpoint"].format(task="*"),
            "failure_reasons": "",
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/evaluation_summary.csv")
    args = parser.parse_args()
    rows = build_summary()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} evaluation rows to {args.output}")


if __name__ == "__main__":
    main()
