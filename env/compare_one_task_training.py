import argparse
import json
import os
import subprocess
from typing import List, Dict, Any


def run_episode(
    task_name: str,
    task_id: int,
    llm_config_path: str,
    embed_config_path: str,
    use_superigor: bool,
    plan_bank_path: str,
    plan_score_path: str,
    explore: float,
    timeout_sec: int = 1800,
) -> Dict[str, Any]:
    cmd = [
        "py",
        ".\\llm_env.py",
        "--task_name",
        task_name,
        "--task_id",
        str(task_id),
        "--llm_config_path",
        llm_config_path,
        "--embed_config_path",
        embed_config_path,
    ]
    env = os.environ.copy()
    env["STARDOJO_USE_SUPERIGOR"] = "1" if use_superigor else "0"
    if use_superigor:
        env["STARDOJO_PLAN_BANK_PATH"] = plan_bank_path
        env["STARDOJO_PLAN_SCORE_PATH"] = plan_score_path
        env["STARDOJO_PLAN_EXPLORE"] = str(explore)

    p = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_sec,
        cwd=os.path.dirname(__file__),
    )
    out = (p.stdout or "") + "\n" + (p.stderr or "")
    success = "Task completed, exiting." in out
    return {
        "success": success,
        "returncode": p.returncode,
        "task_id": task_id,
    }


def evaluate_mode(
    mode_name: str,
    task_name: str,
    task_ids: List[int],
    episodes_per_task: int,
    llm_config_path: str,
    embed_config_path: str,
    use_superigor: bool,
    plan_bank_path: str,
    plan_score_path: str,
    explore: float,
) -> Dict[str, Any]:
    results = []
    for task_id in task_ids:
        for _ in range(episodes_per_task):
            r = run_episode(
                task_name=task_name,
                task_id=task_id,
                llm_config_path=llm_config_path,
                embed_config_path=embed_config_path,
                use_superigor=use_superigor,
                plan_bank_path=plan_bank_path,
                plan_score_path=plan_score_path,
                explore=explore,
            )
            results.append(r)

    total = len(results)
    succ = sum(1 for r in results if r["success"])
    sr = succ / total if total else 0.0
    return {
        "mode": mode_name,
        "total": total,
        "success": succ,
        "success_rate": sr,
        "episodes": results,
    }


def parse_task_ids(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline vs SuperIgor-style training on StarDojo.")
    parser.add_argument("--task_name", default="farming_lite")
    parser.add_argument("--task_ids", default="0,1,2,3")
    parser.add_argument("--episodes_per_task", type=int, default=2)
    parser.add_argument("--train_episodes_per_task", type=int, default=2)
    parser.add_argument("--llm_config_path", default="./conf/openai_config.json")
    parser.add_argument("--embed_config_path", default="./conf/openai_config.json")
    parser.add_argument("--plan_bank_path", default="../SuperIgor/plans/stardojo_eval/sd_full_plans.json")
    parser.add_argument("--plan_score_path", default="./plan_scores_stardojo.json")
    parser.add_argument("--explore_train", type=float, default=0.2)
    parser.add_argument("--explore_eval", type=float, default=0.0)
    parser.add_argument("--output", default="./compare_report.json")
    args = parser.parse_args()

    task_ids = parse_task_ids(args.task_ids)

    # Baseline eval
    baseline = evaluate_mode(
        mode_name="baseline_react",
        task_name=args.task_name,
        task_ids=task_ids,
        episodes_per_task=args.episodes_per_task,
        llm_config_path=args.llm_config_path,
        embed_config_path=args.embed_config_path,
        use_superigor=False,
        plan_bank_path=args.plan_bank_path,
        plan_score_path=args.plan_score_path,
        explore=0.0,
    )

    # "Training": run SuperIgor plan-policy with exploration to update plan scores.
    if os.path.exists(args.plan_score_path):
        os.remove(args.plan_score_path)
    _ = evaluate_mode(
        mode_name="superigor_train",
        task_name=args.task_name,
        task_ids=task_ids,
        episodes_per_task=args.train_episodes_per_task,
        llm_config_path=args.llm_config_path,
        embed_config_path=args.embed_config_path,
        use_superigor=True,
        plan_bank_path=args.plan_bank_path,
        plan_score_path=args.plan_score_path,
        explore=args.explore_train,
    )

    # Eval after training
    trained_eval = evaluate_mode(
        mode_name="superigor_eval_after_train",
        task_name=args.task_name,
        task_ids=task_ids,
        episodes_per_task=args.episodes_per_task,
        llm_config_path=args.llm_config_path,
        embed_config_path=args.embed_config_path,
        use_superigor=True,
        plan_bank_path=args.plan_bank_path,
        plan_score_path=args.plan_score_path,
        explore=args.explore_eval,
    )

    report = {
        "task_name": args.task_name,
        "task_ids": task_ids,
        "baseline": baseline,
        "trained_eval": trained_eval,
        "delta_success_rate": trained_eval["success_rate"] - baseline["success_rate"],
        "note": "This is SuperIgor-style plan-selection learning on StarDojo (not full RL retraining).",
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps({
        "baseline_sr": baseline["success_rate"],
        "trained_sr": trained_eval["success_rate"],
        "delta": report["delta_success_rate"],
        "report_path": args.output,
    }, indent=2))


if __name__ == "__main__":
    main()
