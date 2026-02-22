import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


COUNT_PATTERNS = [
    re.compile(r"^(?:clear|collect|gather|harvest|till|sow|fertilize|water|craft|mine|chop|kill)_(\d+)_"),
    re.compile(r"_(\d+)_"),
]


def parse_count_from_instruction(instruction: str) -> int | None:
    text = str(instruction).strip().lower()
    for patt in COUNT_PATTERNS:
        m = patt.search(text)
        if m:
            try:
                n = int(m.group(1))
                if n > 0:
                    return n
            except Exception:
                return None
    return None


def parse_plan_steps(plan_text: str) -> List[str]:
    text = str(plan_text).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    return [line.strip() for line in text.splitlines() if line.strip()]


def stringify_steps(steps: List[str]) -> str:
    return "\n".join(steps)


def rewrite_count_to_one(step: str) -> str:
    text = str(step).strip()
    text = re.sub(r"count\s*=\s*\d+", "count=1", text)
    text = re.sub(r"quantity\s*=\s*\d+", "quantity=1", text)
    return text


def expand_plan_steps(steps: List[str], n: int) -> Tuple[List[str], bool]:
    if not steps or n <= 1:
        return steps, False

    # Heuristic: keep setup steps once, repeat the last step N times.
    setup = steps[:-1]
    repeat_step = rewrite_count_to_one(steps[-1])
    expanded = setup + [repeat_step for _ in range(n)]
    return expanded, True


def expand_instruction_payload(payload: Dict[str, Any], instruction_name: str, min_count_to_expand: int) -> Tuple[Dict[str, Any], int]:
    plan_options = payload.get("plan_options", [])
    rewards = payload.get("rewards", [])
    if not isinstance(plan_options, list):
        return payload, 0

    n = parse_count_from_instruction(instruction_name)
    if n is None or n < min_count_to_expand:
        return payload, 0

    new_plan_options: List[str] = []
    expanded_count = 0
    for plan_text in plan_options:
        steps = parse_plan_steps(str(plan_text))
        new_steps, changed = expand_plan_steps(steps, n)
        new_plan_options.append(stringify_steps(new_steps))
        if changed:
            expanded_count += 1

    out = dict(payload)
    out["plan_options"] = new_plan_options

    # Keep reward list shape aligned with plan list length.
    if isinstance(rewards, list):
        if len(rewards) < len(new_plan_options):
            rewards = list(rewards) + [0.0] * (len(new_plan_options) - len(rewards))
        elif len(rewards) > len(new_plan_options):
            rewards = list(rewards[: len(new_plan_options)])
        out["rewards"] = rewards

    return out, expanded_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand quantitative plans into repeated subtasks (SuperIgor-style).")
    parser.add_argument("--input", required=True, help="Input plan-bank JSON path.")
    parser.add_argument("--output", required=True, help="Output expanded plan-bank JSON path.")
    parser.add_argument("--min_count_to_expand", type=int, default=2, help="Expand only when extracted quantity >= this value.")
    args = parser.parse_args()

    in_path = Path(args.input)
    data = json.loads(in_path.read_text(encoding="utf-8"))
    instructions = data.get("instructions", {})
    if not isinstance(instructions, dict):
        raise ValueError("Invalid plan bank: `instructions` must be an object")

    new_instructions: Dict[str, Any] = {}
    expanded_instructions = 0
    expanded_plans = 0

    for instruction_name, payload in instructions.items():
        if not isinstance(payload, dict):
            new_instructions[instruction_name] = payload
            continue
        new_payload, cnt = expand_instruction_payload(payload, str(instruction_name), args.min_count_to_expand)
        new_instructions[instruction_name] = new_payload
        if cnt > 0:
            expanded_instructions += 1
            expanded_plans += cnt

    out = dict(data)
    out["instructions"] = new_instructions
    meta = dict(out.get("meta", {})) if isinstance(out.get("meta", {}), dict) else {}
    meta["expanded_instructions"] = expanded_instructions
    meta["expanded_plans"] = expanded_plans
    meta["min_count_to_expand"] = int(args.min_count_to_expand)
    out["meta"] = meta

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "input": str(in_path),
                "output": str(out_path),
                "expanded_instructions": expanded_instructions,
                "expanded_plans": expanded_plans,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

