import argparse
import json
from pathlib import Path


def _clean_list(values):
    out = []
    seen = set()
    for v in values or []:
        s = str(v).strip()
        if not s:
            continue
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def sanitize(skills: dict) -> dict:
    cleaned = {}

    for skill, args in (skills or {}).items():
        if not isinstance(args, dict):
            continue
        cleaned_args = {}
        for arg_name, values in args.items():
            if isinstance(values, list):
                cleaned_values = _clean_list(values)
            else:
                cleaned_values = _clean_list([values])

            # Normalize known aliases
            if skill == "use_tool" and arg_name == "tool":
                cleaned_values = ["hoe" if x == "shovel" else x for x in cleaned_values]
                cleaned_values = _clean_list(cleaned_values)

            cleaned_args[arg_name] = cleaned_values

        cleaned[skill] = cleaned_args

    # Drop unsupported craft item that is usually a building construction, not craft().
    craft_items = cleaned.get("craft", {}).get("item", [])
    if craft_items:
        cleaned["craft"]["item"] = [x for x in craft_items if x != "deluxe_coop"]

    # Remove suspicious/empty placeholders already handled by _clean_list, plus target cleanup.
    if "use_tool" in cleaned and "target" in cleaned["use_tool"]:
        cleaned["use_tool"]["target"] = [x for x in cleaned["use_tool"]["target"] if x != "pet_bowl"]

    return cleaned


def main():
    parser = argparse.ArgumentParser(description="Sanitize generated high-level skills JSON.")
    parser.add_argument("--input", required=True, help="Path to source skills JSON")
    parser.add_argument("--output", required=True, help="Path to output cleaned skills JSON")
    args = parser.parse_args()

    src = Path(args.input)
    dst = Path(args.output)

    with src.open("r", encoding="utf-8-sig") as f:
        raw = json.load(f)

    cleaned = sanitize(raw)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)

    print(f"Saved cleaned skills: {dst}")
    print(f"Skill count: {len(cleaned)}")


if __name__ == "__main__":
    main()

