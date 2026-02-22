import argparse
import json
import math
from typing import Any, Dict, List, Tuple


def _safe_read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return {}
    return data


def _plan_score(stats: Dict[str, Any]) -> float:
    trials = max(1, int(stats.get("trials", 0)))
    success_rate = float(stats.get("successes", 0)) / trials
    avg_return = float(stats.get("sum_return", 0.0)) / trials
    avg_progress = float(stats.get("sum_progress_hits", 0.0)) / trials
    return 0.6 * success_rate + 0.3 * math.tanh(avg_return) + 0.1 * min(1.0, avg_progress / 3.0)


def _rank_plans(plans: List[str], task_scores: Dict[str, Dict[str, Any]]) -> List[Tuple[str, float]]:
    ranked = []
    for p in plans:
        s = task_scores.get(p, {})
        ranked.append((p, _plan_score(s)))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def main() -> None:
    parser = argparse.ArgumentParser(description="Export instruction->plan dataset and DPO chosen/rejected pairs.")
    parser.add_argument("--plan_bank_path", default="./SuperIgor/plans/stardojo_eval/sd_full_plans.json")
    parser.add_argument("--plan_scores_path", default="./runs/plan_scores.json")
    parser.add_argument("--output_instruction_plan_jsonl", default="./runs/instruction_plan.jsonl")
    parser.add_argument("--output_dpo_jsonl", default="./runs/dpo_pairs.jsonl")
    parser.add_argument("--min_trials", type=int, default=1)
    parser.add_argument("--prompt_template", default="Instruction: {instruction}\nProvide the best executable plan.")
    args = parser.parse_args()

    plan_bank = _safe_read_json(args.plan_bank_path)
    plan_scores = _safe_read_json(args.plan_scores_path)

    instructions = plan_bank.get("instructions", {})
    if not isinstance(instructions, dict):
        instructions = {}

    instruction_plan_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []

    for instruction, payload in instructions.items():
        if not isinstance(payload, dict):
            continue
        plans = payload.get("plan_options", [])
        if not isinstance(plans, list) or not plans:
            continue
        plans = [str(x).strip() for x in plans if str(x).strip()]
        if not plans:
            continue

        task_scores = plan_scores.get(instruction, {})
        if not isinstance(task_scores, dict):
            task_scores = {}

        ranked = _rank_plans(plans, task_scores)
        prompt = args.prompt_template.format(instruction=instruction)

        for plan_text, score in ranked:
            stats = task_scores.get(plan_text, {})
            instruction_plan_rows.append({
                "instruction": instruction,
                "prompt": prompt,
                "plan": plan_text,
                "score": score,
                "trials": int(stats.get("trials", 0)),
                "successes": int(stats.get("successes", 0)),
                "sum_return": float(stats.get("sum_return", 0.0)),
                "sum_progress_hits": float(stats.get("sum_progress_hits", 0.0)),
            })

        if len(ranked) >= 2:
            chosen_plan, chosen_score = ranked[0]
            rejected_plan, rejected_score = ranked[-1]
            chosen_trials = int(task_scores.get(chosen_plan, {}).get("trials", 0))
            rejected_trials = int(task_scores.get(rejected_plan, {}).get("trials", 0))
            if chosen_trials >= args.min_trials and rejected_trials >= args.min_trials:
                dpo_rows.append({
                    "instruction": instruction,
                    "prompt": prompt,
                    "chosen": chosen_plan,
                    "rejected": rejected_plan,
                    "chosen_score": chosen_score,
                    "rejected_score": rejected_score,
                    "chosen_trials": chosen_trials,
                    "rejected_trials": rejected_trials,
                })

    with open(args.output_instruction_plan_jsonl, "w", encoding="utf-8") as f:
        for row in instruction_plan_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(args.output_dpo_jsonl, "w", encoding="utf-8") as f:
        for row in dpo_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({
        "instructions_total": len(instructions),
        "instruction_plan_rows": len(instruction_plan_rows),
        "dpo_rows": len(dpo_rows),
        "instruction_plan_path": args.output_instruction_plan_jsonl,
        "dpo_path": args.output_dpo_jsonl,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
