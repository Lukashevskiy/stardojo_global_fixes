import argparse
import json
import os
import subprocess
from typing import Any, Dict, List


def run_episode(
    task_name: str,
    task_id: int,
    llm_config_path: str,
    embed_config_path: str,
    use_superigor: bool,
    plan_bank_path: str,
    plan_score_path: str,
    plan_dynamic_bank_path: str,
    trajectory_log_path: str,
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
    env["STARDOJO_PLAN_BANK_PATH"] = plan_bank_path
    env["STARDOJO_PLAN_SCORE_PATH"] = plan_score_path
    env["STARDOJO_PLAN_DYNAMIC_BANK_PATH"] = plan_dynamic_bank_path
    env["STARDOJO_TRAJECTORY_LOG_PATH"] = trajectory_log_path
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
        "task_id": task_id,
        "success": success,
        "returncode": p.returncode,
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
    plan_dynamic_bank_path: str,
    trajectory_log_path: str,
    explore: float,
) -> Dict[str, Any]:
    episodes: List[Dict[str, Any]] = []
    for task_id in task_ids:
        for _ in range(episodes_per_task):
            result = run_episode(
                task_name=task_name,
                task_id=task_id,
                llm_config_path=llm_config_path,
                embed_config_path=embed_config_path,
                use_superigor=use_superigor,
                plan_bank_path=plan_bank_path,
                plan_score_path=plan_score_path,
                plan_dynamic_bank_path=plan_dynamic_bank_path,
                trajectory_log_path=trajectory_log_path,
                explore=explore,
            )
            episodes.append(result)
    total = len(episodes)
    success_count = sum(1 for e in episodes if e["success"])
    return {
        "mode": mode_name,
        "total": total,
        "success": success_count,
        "success_rate": success_count / total if total else 0.0,
        "episodes": episodes,
    }


def parse_task_ids(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _maybe_remove(path: str) -> None:
    if path and os.path.exists(path):
        os.remove(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real SuperIgor-like loop on StarDojo (without RL tuning).")
    parser.add_argument("--task_name", default="farming_lite")
    parser.add_argument("--task_ids", default="0,1,2,3")
    parser.add_argument("--baseline_episodes_per_task", type=int, default=1)
    parser.add_argument("--train_rounds", type=int, default=3)
    parser.add_argument("--train_episodes_per_task", type=int, default=2)
    parser.add_argument("--eval_episodes_per_task", type=int, default=1)
    parser.add_argument("--llm_config_path", default="./conf/openai_config.json")
    parser.add_argument("--embed_config_path", default="./conf/openai_config.json")
    parser.add_argument("--plan_bank_path", default="../SuperIgor/plans/stardojo_eval/sd_full_plans.json")
    parser.add_argument("--plan_score_path", default="./plan_scores_stardojo.json")
    parser.add_argument("--plan_dynamic_bank_path", default="./plan_bank_dynamic_stardojo.json")
    parser.add_argument("--trajectory_log_path", default="./trajectory_log_stardojo.jsonl")
    parser.add_argument("--explore_train", type=float, default=0.25)
    parser.add_argument("--explore_eval", type=float, default=0.0)
    parser.add_argument("--clean_state", action="store_true")
    parser.add_argument("--output", default="./superigor_real_loop_report.json")
    args = parser.parse_args()

    task_ids = parse_task_ids(args.task_ids)
    if args.clean_state:
        _maybe_remove(args.plan_score_path)
        _maybe_remove(args.plan_dynamic_bank_path)
        _maybe_remove(args.trajectory_log_path)

    baseline = evaluate_mode(
        mode_name="baseline_react",
        task_name=args.task_name,
        task_ids=task_ids,
        episodes_per_task=args.baseline_episodes_per_task,
        llm_config_path=args.llm_config_path,
        embed_config_path=args.embed_config_path,
        use_superigor=False,
        plan_bank_path=args.plan_bank_path,
        plan_score_path=args.plan_score_path,
        plan_dynamic_bank_path=args.plan_dynamic_bank_path,
        trajectory_log_path=args.trajectory_log_path,
        explore=0.0,
    )

    rounds: List[Dict[str, Any]] = []
    for ridx in range(args.train_rounds):
        train_result = evaluate_mode(
            mode_name=f"train_round_{ridx + 1}",
            task_name=args.task_name,
            task_ids=task_ids,
            episodes_per_task=args.train_episodes_per_task,
            llm_config_path=args.llm_config_path,
            embed_config_path=args.embed_config_path,
            use_superigor=True,
            plan_bank_path=args.plan_bank_path,
            plan_score_path=args.plan_score_path,
            plan_dynamic_bank_path=args.plan_dynamic_bank_path,
            trajectory_log_path=args.trajectory_log_path,
            explore=args.explore_train,
        )
        eval_result = evaluate_mode(
            mode_name=f"eval_round_{ridx + 1}",
            task_name=args.task_name,
            task_ids=task_ids,
            episodes_per_task=args.eval_episodes_per_task,
            llm_config_path=args.llm_config_path,
            embed_config_path=args.embed_config_path,
            use_superigor=True,
            plan_bank_path=args.plan_bank_path,
            plan_score_path=args.plan_score_path,
            plan_dynamic_bank_path=args.plan_dynamic_bank_path,
            trajectory_log_path=args.trajectory_log_path,
            explore=args.explore_eval,
        )
        rounds.append({"round": ridx + 1, "train": train_result, "eval": eval_result})

    final_eval = rounds[-1]["eval"] if rounds else None
    report = {
        "task_name": args.task_name,
        "task_ids": task_ids,
        "baseline": baseline,
        "rounds": rounds,
        "final_eval": final_eval,
        "delta_success_rate_vs_baseline": (
            (final_eval["success_rate"] - baseline["success_rate"]) if final_eval else None
        ),
        "artifacts": {
            "plan_scores": args.plan_score_path,
            "dynamic_plan_bank": args.plan_dynamic_bank_path,
            "trajectory_log": args.trajectory_log_path,
        },
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "baseline_sr": baseline["success_rate"],
        "final_sr": final_eval["success_rate"] if final_eval else None,
        "delta": report["delta_success_rate_vs_baseline"],
        "report_path": args.output,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
