import argparse
import glob
import json
import re
from pathlib import Path
from typing import Dict, List, Set


SKILL_FILES = [
    "agent/stardojo/environment/stardew/atomic_skills/basic_skills.py",
    "agent/stardojo/environment/stardew/composite_skills/buy_item.py",
    "agent/stardojo/environment/stardew/composite_skills/farm.py",
    "agent/stardojo/environment/stardew/composite_skills/go_home.py",
    "agent/stardojo/environment/stardew/composite_skills/go_through_door.py",
    "agent/stardojo/environment/stardew/composite_skills/shopping.py",
]


def load_registered_skills(root: Path) -> Set[str]:
    skills: Set[str] = set()
    patt = re.compile(r'@register_skill\("([^"]+)"\)')
    for rel in SKILL_FILES:
        p = root / rel
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        for m in patt.finditer(txt):
            skills.add(m.group(1))
    return skills


def extract_skill_name(step: str) -> str:
    s = str(step).strip()
    if not s:
        return ""
    if "(" not in s:
        return ""
    return s.split("(", 1)[0].strip()


def is_valid_step(step: str, skills: Set[str]) -> bool:
    name = extract_skill_name(step)
    return bool(name and name in skills and step.strip().endswith(")"))


def iter_rows(paths: List[str]):
    for pattern in paths:
        for fp in glob.glob(pattern):
            p = Path(fp)
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    yield obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Build StarDojo-native plan bank from trajectory logs.")
    parser.add_argument(
        "--trajectory_glob",
        nargs="+",
        default=["./runs/trajectory_log*.jsonl", "./runs/traj*.jsonl"],
        help="One or more glob patterns for trajectory logs.",
    )
    parser.add_argument("--min_plan_len", type=int, default=1)
    parser.add_argument("--min_count_per_plan", type=int, default=1)
    parser.add_argument("--output", default="./runs/stardojo_native_plans.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    skills = load_registered_skills(root)

    plan_rewards: Dict[str, Dict[str, List[float]]] = {}
    invalid_rows = 0
    total_rows = 0

    for row in iter_rows(args.trajectory_glob):
        total_rows += 1
        task = str(row.get("task") or "").strip()
        traj = row.get("trajectory") or []
        if not task or not isinstance(traj, list):
            invalid_rows += 1
            continue
        clean_steps = [str(s).strip() for s in traj if str(s).strip()]
        valid_steps = [s for s in clean_steps if is_valid_step(s, skills)]
        if len(valid_steps) < args.min_plan_len:
            invalid_rows += 1
            continue
        plan_text = "\n".join(valid_steps)
        reward = float(row.get("episode_return", 0.0))
        if task not in plan_rewards:
            plan_rewards[task] = {}
        if plan_text not in plan_rewards[task]:
            plan_rewards[task][plan_text] = []
        plan_rewards[task][plan_text].append(reward)

    instructions = {}
    mapping_plan_to_instruction: Dict[str, List[str]] = {}

    for task, plans in plan_rewards.items():
        kept_plans = []
        kept_rewards = []
        for plan_text, rewards in plans.items():
            if len(rewards) < args.min_count_per_plan:
                continue
            kept_plans.append(plan_text)
            kept_rewards.append(sum(rewards) / len(rewards))
            mapping_plan_to_instruction.setdefault(plan_text, []).append(task)
        if not kept_plans:
            continue
        mean_reward = sum(kept_rewards) / len(kept_rewards)
        instructions[task] = {
            "instruction": task,
            "plan_options": kept_plans,
            "rewards": kept_rewards,
            "mean_reward": mean_reward,
        }

    out = {
        "instructions": instructions,
        "mapping_plan_to_instruction": mapping_plan_to_instruction,
        "meta": {
            "total_rows": total_rows,
            "invalid_rows": invalid_rows,
            "skills_count": len(skills),
        },
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "output": str(out_path),
                "instructions": len(instructions),
                "total_rows": total_rows,
                "invalid_rows": invalid_rows,
                "skills_count": len(skills),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
