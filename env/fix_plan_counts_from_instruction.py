import argparse
import json
import re
from pathlib import Path
from typing import Dict, List


TARGET_SKILLS_BY_INTENT = {
    "clear": {"clear_weed", "use_tool", "repeatuse_tool"},
    "kill": {"use_tool", "repeatuse_tool"},
    "harvest": {"harvest"},
    "sow": {"sow_seeds"},
    "fertilize": {"fertilize"},
    "till": {"use_tool"},
}

ALL_COUNTABLE_SKILLS = {
    "clear_weed",
    "use_tool",
    "repeatuse_tool",
    "harvest",
    "sow_seeds",
    "fertilize",
    "buy_item",
    "craft",
    "sell_item",
}


def extract_count_from_instruction(instruction: str) -> int | None:
    m = re.search(r"_(\d+)_", instruction)
    if m:
        return int(m.group(1))
    return None


def detect_instruction_intent(instruction: str) -> str | None:
    low = instruction.lower()
    for intent in ("clear", "kill", "harvest", "sow", "fertilize", "till"):
        if intent in low:
            return intent
    return None


def add_count_if_missing(step: str, count: int, allowed_skills: set[str]) -> str:
    s = step.strip()
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\((.*)\)$", s)
    if not m:
        return s
    fn = m.group(1)
    args = m.group(2).strip()

    if fn not in allowed_skills:
        return s
    if "count=" in args.replace(" ", ""):
        return s

    if args == "":
        return f"{fn}(count={count})"
    return f"{fn}({args}, count={count})"


def patch_plan_text(plan_text: str, count: int, allowed_skills: set[str]) -> str:
    lines = [ln for ln in str(plan_text).split("\n")]
    out: List[str] = []
    for ln in lines:
        raw = ln.strip()
        if not raw:
            continue
        out.append(add_count_if_missing(raw, count, allowed_skills))
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inject count=... into quantitative subtasks based on instruction name.")
    parser.add_argument("--input", required=True, help="Path to source plan-bank JSON")
    parser.add_argument("--output", required=True, help="Path to output plan-bank JSON")
    parser.add_argument(
        "--mode",
        choices=["intent", "all"],
        default="intent",
        help="intent: add count only to intent-related skills; all: add count to all countable skills including preparation steps.",
    )
    args = parser.parse_args()

    src = Path(args.input)
    dst = Path(args.output)
    data = json.loads(src.read_text(encoding="utf-8-sig"))

    instructions: Dict[str, dict] = data.get("instructions", {})
    touched_instr = 0
    touched_plans = 0

    for instruction, payload in instructions.items():
        if not isinstance(payload, dict):
            continue
        count = extract_count_from_instruction(str(instruction))
        if not count:
            continue
        if args.mode == "all":
            allowed_skills = ALL_COUNTABLE_SKILLS
        else:
            intent = detect_instruction_intent(str(instruction))
            if not intent:
                continue
            allowed_skills = TARGET_SKILLS_BY_INTENT.get(intent, set())
            if not allowed_skills:
                continue
        plan_options = payload.get("plan_options", [])
        if not isinstance(plan_options, list) or not plan_options:
            continue

        new_opts = []
        changed_local = False
        for p in plan_options:
            old = str(p)
            new = patch_plan_text(old, count, allowed_skills)
            if new != old:
                touched_plans += 1
                changed_local = True
            new_opts.append(new)
        if changed_local:
            touched_instr += 1
        payload["plan_options"] = new_opts

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved: {dst}")
    print(f"Instructions patched: {touched_instr}")
    print(f"Plan options patched: {touched_plans}")


if __name__ == "__main__":
    main()
