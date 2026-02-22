import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


def load_plan_instructions(plan_bank_path: str) -> set[str]:
    p = Path(plan_bank_path)
    if not p.exists():
        return set()
    data = json.loads(p.read_text(encoding="utf-8"))
    instructions = data.get("instructions", {})
    if not isinstance(instructions, dict):
        return set()
    return set(instructions.keys())


def load_plan_options_map(plan_bank_path: str) -> Dict[str, List[str]]:
    p = Path(plan_bank_path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    instructions = data.get("instructions", {})
    if not isinstance(instructions, dict):
        return {}

    out: Dict[str, List[str]] = {}
    for instruction, payload in instructions.items():
        if not isinstance(payload, dict):
            out[str(instruction)] = []
            continue
        plans = payload.get("plan_options", [])
        if not isinstance(plans, list):
            plans = []
        out[str(instruction)] = [str(p) for p in plans if str(p).strip()]
    return out


def collect_task_pool(task_suites: List[str], plan_instruction_keys: set[str]) -> List[Tuple[str, int, str]]:
    """
    Returns tuples: (task_name, task_id, instruction_key)
    """
    pool: List[Tuple[str, int, str]] = []
    suite_dir = Path(__file__).parent / "tasks" / "task_suite"
    for suite in task_suites:
        fp = suite_dir / f"{suite}.yaml"
        if not fp.exists():
            continue
        task_dict = yaml.safe_load(fp.read_text(encoding="utf-8")) or {}
        items = list(task_dict.items())
        for idx, (task_key, _) in enumerate(items):
            if task_key in plan_instruction_keys:
                pool.append((suite, idx, task_key))
    return pool


def run_episode(
    task_name: str,
    task_id: int,
    llm_config_path: str,
    embed_config_path: str,
    cwd: str,
    stream_output: bool = False,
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
    if stream_output:
        out_lines: List[str] = []
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            out_lines.append(line)
            print(f"[LLM_ENV] {line}")
        proc.wait()
        out = "\n".join(out_lines)
        returncode = proc.returncode
    else:
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
        out = (p.stdout or "") + "\n" + (p.stderr or "")
        returncode = p.returncode

    success = "Task completed, exiting." in out
    return {
        "task_name": task_name,
        "task_id": task_id,
        "success": success,
        "returncode": returncode,
    }


def summarize_from_traj(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    unique_instructions = set()
    unique_plans = set()
    for r in rows:
        t = r.get("task")
        sp = r.get("selected_plan")
        if t:
            unique_instructions.add(str(t))
        if sp:
            unique_plans.add(str(sp))
    return {
        "rows": len(rows),
        "unique_instructions": len(unique_instructions),
        "unique_plans": len(unique_plans),
    }


def read_last_trajectory_row(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    rows = [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows:
        return {}
    try:
        return json.loads(rows[-1])
    except Exception:
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect SuperIgor-style StarDojo dataset (instruction->plans->rewards).")
    parser.add_argument("--task_suites", default="farming,exploration,social,crafting,combat")
    parser.add_argument("--max_instructions", type=int, default=100)
    parser.add_argument("--episodes_per_instruction", type=int, default=4)
    parser.add_argument(
        "--episodes_mode",
        choices=["fixed", "all_plans"],
        default="fixed",
        help="fixed: use episodes_per_instruction for every instruction; all_plans: run one episode per plan option."
    )
    parser.add_argument("--llm_config_path", default="./conf/openai_config.json")
    parser.add_argument("--embed_config_path", default="./conf/openai_config.json")
    parser.add_argument("--plan_bank_path", default="../SuperIgor/plans/stardojo_eval/sd_full_plans_fixed.json")
    parser.add_argument("--trajectory_log_path", default="./traj_superigor_dataset.jsonl")
    parser.add_argument("--invalid_step_log_path", default="./invalid_steps_superigor_dataset.jsonl")
    parser.add_argument("--plan_score_path", default="./plan_scores_superigor_dataset.json")
    parser.add_argument("--plan_explore", type=float, default=0.35)
    parser.add_argument("--output_report", default="./superigor_collection_report.json")
    parser.add_argument("--verbose", action="store_true", help="Print per-instruction and per-episode progress logs.")
    parser.add_argument("--stream_llm_env", action="store_true", help="Stream llm_env.py logs in real time.")
    args = parser.parse_args()

    os.environ["STARDOJO_USE_SUPERIGOR"] = "1"
    os.environ["STARDOJO_SUBTASK_AS_TASK"] = "1"
    os.environ["STARDOJO_HUMAN_TASK_DESC"] = "0"
    os.environ["STARDOJO_STRICT_SKILLS"] = "1"
    os.environ["STARDOJO_PLAN_BANK_PATH"] = args.plan_bank_path
    os.environ["STARDOJO_TRAJECTORY_LOG_PATH"] = args.trajectory_log_path
    os.environ["STARDOJO_INVALID_STEP_LOG_PATH"] = args.invalid_step_log_path
    os.environ["STARDOJO_PLAN_SCORE_PATH"] = args.plan_score_path
    os.environ["STARDOJO_PLAN_EXPLORE"] = str(args.plan_explore)

    plan_options_map = load_plan_options_map(args.plan_bank_path)
    plan_keys = set(plan_options_map.keys())
    suites = [x.strip() for x in args.task_suites.split(",") if x.strip()]
    pool = collect_task_pool(suites, plan_keys)
    pool = pool[: args.max_instructions]

    results: List[Dict[str, Any]] = []
    planned_episodes = 0
    if args.verbose:
        print(f"[INFO] Instructions selected: {len(pool)}")
    for task_name, task_id, instruction_key in pool:
        if args.episodes_mode == "all_plans":
            n_episodes = max(1, len(plan_options_map.get(instruction_key, [])))
        else:
            n_episodes = args.episodes_per_instruction
        planned_episodes += n_episodes
        if args.verbose:
            print(
                f"[INSTRUCTION] suite={task_name} task_id={task_id} instruction={instruction_key} "
                f"plans={len(plan_options_map.get(instruction_key, []))} episodes={n_episodes}"
            )
        for _ in range(n_episodes):
            r = run_episode(
                task_name=task_name,
                task_id=task_id,
                llm_config_path=args.llm_config_path,
                embed_config_path=args.embed_config_path,
                cwd=str(Path(__file__).parent),
                stream_output=args.stream_llm_env,
            )
            r["instruction"] = instruction_key
            results.append(r)
            if args.verbose:
                traj = read_last_trajectory_row(args.trajectory_log_path)
                selected_plan = str(traj.get("selected_plan", "")).replace("\n", " | ")
                last_subtask = ""
                subgoals = traj.get("subgoals", [])
                if isinstance(subgoals, list) and subgoals:
                    last_subtask = str(subgoals[-1])
                last_action = ""
                actions = traj.get("trajectory", [])
                if isinstance(actions, list) and actions:
                    last_action = str(actions[-1])
                print(
                    f"[EPISODE] success={r['success']} rc={r['returncode']} "
                    f"instruction={instruction_key} "
                    f"subtask={last_subtask if last_subtask else '-'} "
                    f"action={last_action if last_action else '-'} "
                    f"plan={selected_plan[:240] if selected_plan else '-'}"
                )

    total = len(results)
    success = sum(1 for r in results if r["success"])
    summary = summarize_from_traj(args.trajectory_log_path)
    report = {
        "requested_max_instructions": args.max_instructions,
        "episodes_per_instruction": args.episodes_per_instruction,
        "episodes_mode": args.episodes_mode,
        "selected_instructions": len(pool),
        "episodes_planned": planned_episodes,
        "episodes_total": total,
        "episodes_success": success,
        "success_rate": (success / total) if total else 0.0,
        "trajectory_summary": summary,
        "artifacts": {
            "plan_bank_path": args.plan_bank_path,
            "plan_score_path": args.plan_score_path,
            "trajectory_log_path": args.trajectory_log_path,
            "invalid_step_log_path": args.invalid_step_log_path,
        },
    }
    Path(args.output_report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
