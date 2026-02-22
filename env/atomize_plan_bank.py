import argparse
import ast
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _parse_steps(plan_text: str) -> list[str]:
    t = str(plan_text).strip()
    if not t:
        return []
    try:
        parsed = ast.literal_eval(t)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    return [line.strip() for line in t.splitlines() if line.strip()]


def _safe_eval(node: ast.AST) -> Any:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parts = []
        cur = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def _sanitize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_") or "step"


def _base_from_call(step: str) -> tuple[str, int]:
    """Return (base_label, repeat_count)."""
    try:
        call = ast.parse(step, mode="eval").body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            return _sanitize(step), 1
        fn = call.func.id
        kwargs: dict[str, Any] = {}

        for kw in call.keywords:
            if kw.arg:
                kwargs[kw.arg] = _safe_eval(kw.value)

        # Positional for common signatures
        if fn in {"move", "move_to"}:
            if len(call.args) >= 1 and "x" not in kwargs:
                kwargs["x"] = _safe_eval(call.args[0])
            if len(call.args) >= 2 and "y" not in kwargs:
                kwargs["y"] = _safe_eval(call.args[1])
        if fn in {"interact", "use"} and len(call.args) >= 1 and "direction" not in kwargs:
            kwargs["direction"] = _safe_eval(call.args[0])

        repeat = 1
        if isinstance(kwargs.get("count"), int) and kwargs["count"] > 1:
            repeat = int(kwargs["count"])
        elif isinstance(kwargs.get("quantity"), int) and kwargs["quantity"] > 1:
            repeat = int(kwargs["quantity"])

        target = kwargs.get("target") or kwargs.get("item") or kwargs.get("item_type") or kwargs.get("location")

        if fn == "clear_weed":
            return "weed_hit", repeat
        if fn == "use_tool" and target:
            return f"{_sanitize(str(target))}_hit", repeat
        if fn == "use" and kwargs.get("direction"):
            return f"use_{_sanitize(str(kwargs['direction']))}", repeat
        if fn == "interact" and kwargs.get("direction"):
            return f"interact_{_sanitize(str(kwargs['direction']))}", repeat
        if fn == "choose_item":
            idx = kwargs.get("slot_index")
            if idx is None and call.args:
                idx = _safe_eval(call.args[0])
            return f"choose_item_{_sanitize(str(idx))}", repeat
        if fn in {"move_to", "navigate"} and target:
            return f"move_to_{_sanitize(str(target))}", repeat
        if fn == "move":
            x = kwargs.get("x", 0)
            y = kwargs.get("y", 0)
            return f"move_{_sanitize(str(x))}_{_sanitize(str(y))}", repeat
        if fn in {"craft", "fertilize", "sow", "harvest", "buy_item", "sell_item"} and target:
            return f"{_sanitize(fn)}_{_sanitize(str(target))}", repeat

        if target:
            return f"{_sanitize(fn)}_{_sanitize(str(target))}", repeat
        return _sanitize(fn), repeat
    except Exception:
        return _sanitize(step), 1


def atomize_plan_steps(plan_steps: list[str]) -> list[str]:
    expanded: list[str] = []
    for step in plan_steps:
        base, repeat = _base_from_call(step)
        expanded.extend([base] * max(1, int(repeat)))

    counts = Counter(expanded)
    seen = defaultdict(int)
    atomic: list[str] = []
    for base in expanded:
        if counts[base] > 1:
            seen[base] += 1
            atomic.append(f"{base}_{seen[base]}")
        else:
            atomic.append(base)
    return atomic


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert plan-bank plans into atomic numbered subtasks.")
    parser.add_argument("--input", required=True, help="Path to source plan-bank JSON")
    parser.add_argument("--output", required=True, help="Path to output atomic plan-bank JSON")
    args = parser.parse_args()

    src = Path(args.input)
    dst = Path(args.output)

    with src.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)

    instructions = data.get("instructions", {})
    for task_name, payload in instructions.items():
        plan_options = payload.get("plan_options", [])
        atomic_options: list[str] = []

        for plan_text in plan_options:
            steps = _parse_steps(str(plan_text))
            atomic_steps = atomize_plan_steps(steps)
            atomic_options.append(json.dumps(atomic_steps, ensure_ascii=False))

        payload["plan_options"] = atomic_options

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Saved atomic plan-bank: {dst}")


if __name__ == "__main__":
    main()
