import argparse
import json
import os
import re
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


def load_plan_bank(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def safe_name(text: str, max_len: int = 120) -> str:
    """Windows-safe filename fragment."""
    t = re.sub(r'[<>:"/\\|?*]+', "_", str(text))
    t = re.sub(r"\s+", "_", t).strip(" ._")
    if not t:
        t = "item"
    return t[:max_len]


def collect_suite_tasks(suite_name: str) -> List[Tuple[int, str]]:
    suite_path = Path(__file__).parent / "tasks" / "task_suite" / f"{suite_name}.yaml"
    if not suite_path.exists():
        return []
    task_dict = yaml.safe_load(suite_path.read_text(encoding="utf-8")) or {}
    out: List[Tuple[int, str]] = []
    for idx, (instruction_key, _) in enumerate(task_dict.items()):
        out.append((idx, str(instruction_key)))
    return out


def load_instruction_suite_map(instructions_path: Path) -> Dict[str, str]:
    if not instructions_path.exists():
        return {}
    data = json.loads(instructions_path.read_text(encoding="utf-8-sig"))
    rows = data.get("instructions", []) if isinstance(data, dict) else data
    out: Dict[str, str] = {}
    if isinstance(rows, list):
        for r in rows:
            if not isinstance(r, dict):
                continue
            ins = str(r.get("instruction", "")).strip()
            suite = str(r.get("suite", "")).strip()
            if ins and suite:
                out[ins] = suite
    return out


def build_task_id_map(task_suites: List[str]) -> Dict[Tuple[str, str], int]:
    out: Dict[Tuple[str, str], int] = {}
    for s in task_suites:
        for tid, ins in collect_suite_tasks(s):
            out[(s, ins)] = tid
    return out


def write_single_instruction_bank(instruction: str, plan_text: str, dst_path: Path) -> None:
    payload = {
        "instructions": {
            instruction: {
                "instruction": instruction,
                "plan_options": [plan_text],
                "rewards": [0.0],
                "mean_reward": -1,
            }
        }
    }
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_last_jsonl_row(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lines:
        return {}
    try:
        return json.loads(lines[-1])
    except Exception:
        return {}


def tail_lines(text: str, n: int = 30) -> str:
    lines = [x for x in str(text).splitlines() if x.strip()]
    if not lines:
        return ""
    return "\n".join(lines[-n:])


def start_stream_reader(proc: subprocess.Popen, log_path: Path, prefix: str) -> Dict[str, Any]:
    tail = deque(maxlen=160)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = log_path.open("w", encoding="utf-8", errors="ignore")

    def _reader() -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            fh.write(line)
            fh.flush()
            line_s = line.rstrip("\n")
            tail.append(line_s)
            print(f"[{prefix}] {line}", end="")

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    return {"thread": t, "fh": fh, "tail": tail}


def stop_stream_reader(state: Dict[str, Any]) -> str:
    t = state.get("thread")
    fh = state.get("fh")
    if t is not None:
        t.join(timeout=3.0)
    if fh is not None:
        fh.close()
    tail = state.get("tail")
    if tail is None:
        return ""
    return "\n".join(list(tail))


def write_outputs(rows: List[Dict[str, Any]], output_json: Path, output_tsv: Path, mode_suite: str) -> None:
    agg: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        key = r["instruction"]
        if key not in agg:
            agg[key] = {
                "instruction": key,
                "n_runs": 0,
                "successes": 0,
                "sum_return": 0.0,
                "sum_progress": 0,
            }
        a = agg[key]
        a["n_runs"] += 1
        a["successes"] += 1 if r["success"] else 0
        a["sum_return"] += float(r["episode_return"])
        a["sum_progress"] += int(r["progress_hits"])

    summary = []
    for _, a in agg.items():
        n = max(1, int(a["n_runs"]))
        summary.append(
            {
                "instruction": a["instruction"],
                "n_runs": a["n_runs"],
                "success_rate": a["successes"] / n,
                "avg_return": a["sum_return"] / n,
                "avg_progress_hits": a["sum_progress"] / n,
            }
        )

    report = {"suite_name": mode_suite, "rows": rows, "summary": summary}
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    tsv_lines = [
        "suite_name\ttask_id\tinstruction\tplan_index\tworker_id\tsuccess\tepisode_return\tprogress_hits\tplan_text"
    ]
    for r in rows:
        plan_one_line = str(r["plan_text"]).replace("\n", " | ")
        tsv_lines.append(
            f"{r['suite_name']}\t{r['task_id']}\t{r['instruction']}\t{r.get('plan_index', -1)}\t{r['worker_id']}\t"
            f"{int(bool(r['success']))}\t{r['episode_return']}\t{r['progress_hits']}\t{plan_one_line}"
        )
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    output_tsv.write_text("\n".join(tsv_lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 4 fixed-plan episodes per instruction (plan#1..plan#4) with checkpoint/resume."
    )
    parser.add_argument("--suite_name", default="auto", help="Specific suite or 'auto' for whole lite mapping.")
    parser.add_argument(
        "--task_suites",
        default="farming_lite,exploration_lite,social_lite,crafting_lite,combat_lite,open",
        help="Suite list for task-id lookup when suite_name=auto.",
    )
    parser.add_argument(
        "--instructions_path",
        default="../SuperIgor/external/stardojo/instructions_stardojo_lite.json",
        help="Instruction->suite mapping JSON for auto mode.",
    )
    parser.add_argument("--plan_bank_path", required=True)
    parser.add_argument("--llm_config_path", default="./conf/openai_config.json")
    parser.add_argument("--embed_config_path", default="./conf/openai_config.json")
    parser.add_argument("--max_instructions", type=int, default=0, help="0 = all")
    parser.add_argument("--base_port", type=int, default=6000)
    parser.add_argument("--new_game", action="store_true", help="Pass --new_game to llm_env workers.")
    parser.add_argument("--stagger_start_sec", type=float, default=10.0, help="Delay between worker starts in a batch.")
    parser.add_argument("--launch_retries", type=int, default=2, help="Retries when worker fails before trajectory.")
    parser.add_argument("--timeout_sec", type=int, default=2400)
    parser.add_argument("--checkpoint_every", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force_rerun", action="store_true", help="Ignore previous report rows even if --resume.")
    parser.add_argument("--output_json", default="./runs/four_plan_eval/report.json")
    parser.add_argument("--output_tsv", default="./runs/four_plan_eval/report.tsv")
    args = parser.parse_args()

    cwd = Path(__file__).parent
    repo_root = cwd.parent
    plan_bank = load_plan_bank(Path(args.plan_bank_path))
    instructions_payload = plan_bank.get("instructions", {})
    plan_instructions = [str(k) for k in instructions_payload.keys()]

    if args.suite_name == "auto":
        suites = [s.strip() for s in args.task_suites.split(",") if s.strip()]
        instruction_suite_map = load_instruction_suite_map(Path(args.instructions_path))
    else:
        suites = [args.suite_name]
        instruction_suite_map = {}
        for _, ins in collect_suite_tasks(args.suite_name):
            instruction_suite_map[ins] = args.suite_name

    task_id_map = build_task_id_map(suites)

    out_json = Path(args.output_json)
    out_tsv = Path(args.output_tsv)
    rows: List[Dict[str, Any]] = []
    done_plan_keys = set()
    if args.resume and out_json.exists() and not args.force_rerun:
        try:
            old = json.loads(out_json.read_text(encoding="utf-8"))
            rows = list(old.get("rows", []))
            for r in rows:
                instruction = str(r.get("instruction", "")).strip()
                plan_index = int(r.get("plan_index", -1))
                if instruction and plan_index >= 0:
                    done_plan_keys.add((instruction, plan_index))
            print(f"[RESUME] loaded_rows={len(rows)} done_plan_keys={len(done_plan_keys)} from {out_json}")
        except Exception:
            rows = []
    elif args.force_rerun:
        print("[RESUME] force_rerun=1, ignoring previous report rows.")

    run_dir = cwd / "runs" / "four_plan_eval"
    run_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    start_ts = time.time()
    total_candidates = 0
    # Estimate total episodes upfront (all plan options for matched instructions, up to max_instructions).
    for instruction in plan_instructions:
        suite_name = instruction_suite_map.get(instruction, "")
        if not suite_name:
            continue
        task_id = task_id_map.get((suite_name, instruction))
        if task_id is None:
            continue
        payload = instructions_payload.get(instruction)
        if not isinstance(payload, dict):
            continue
        plans = payload.get("plan_options", [])
        if not isinstance(plans, list) or not plans:
            continue
        total_candidates += len(plans)
        if args.max_instructions > 0 and total_candidates >= args.max_instructions * 64:
            break

    def print_live_metrics(prefix: str) -> None:
        elapsed = max(1e-6, time.time() - start_ts)
        episodes_done = len(rows)
        eps_per_hour = episodes_done * 3600.0 / elapsed
        avg_ep_sec = elapsed / max(1, episodes_done)
        remaining = max(0, total_candidates - episodes_done)
        eta_sec = remaining * avg_ep_sec
        eta_h = int(eta_sec // 3600)
        eta_m = int((eta_sec % 3600) // 60)
        print(
            f"{prefix} episodes_done={episodes_done}/{total_candidates} "
            f"eps_per_hour={eps_per_hour:.2f} avg_ep_sec={avg_ep_sec:.1f} "
            f"eta={eta_h:02d}:{eta_m:02d}"
        )

    try:
        for instruction in plan_instructions:
            if args.max_instructions > 0 and processed >= args.max_instructions:
                break

            suite_name = instruction_suite_map.get(instruction, "")
            if not suite_name:
                print(f"[SKIP-NOMAP] instruction={instruction}")
                continue
            task_id = task_id_map.get((suite_name, instruction))
            if task_id is None:
                print(f"[SKIP-NOTASK] suite={suite_name} instruction={instruction}")
                continue

            payload = instructions_payload.get(instruction)
            if not isinstance(payload, dict):
                print(f"[SKIP-BADPAYLOAD] instruction={instruction}")
                continue
            plans = payload.get("plan_options", [])
            if not isinstance(plans, list) or not plans:
                print(f"[SKIP-NOPLANS] instruction={instruction}")
                continue

            chosen_plans_all = [str(p) for p in plans if str(p).strip()]
            if not chosen_plans_all:
                print(f"[SKIP-EMPTYPLANS] instruction={instruction}")
                continue

            # Resume by (instruction, plan_index), not by instruction only.
            pending_plan_indices = [
                idx for idx in range(len(chosen_plans_all)) if (instruction, idx) not in done_plan_keys
            ]
            if not pending_plan_indices:
                print(
                    f"[SKIP-DONE] instruction={instruction} suite={suite_name} "
                    f"plans_total={len(chosen_plans_all)}"
                )
                processed += 1
                continue

            print(
                f"[INSTRUCTION] suite={suite_name} task_id={task_id} instruction={instruction} "
                f"plans_total={len(chosen_plans_all)} pending={len(pending_plan_indices)}"
            )

            # Run ALL plan variants in batches of 4 envs.
            for batch_start in range(0, len(pending_plan_indices), 4):
                chunk_plan_indices = pending_plan_indices[batch_start: batch_start + 4]
                chunk = [chosen_plans_all[i] for i in chunk_plan_indices]
                print(
                    f"[BATCH] instruction={instruction} "
                    f"plans {batch_start + 1}-{batch_start + len(chunk)} / {len(pending_plan_indices)}"
                )

                procs: List[subprocess.Popen] = []
                worker_meta: List[Dict[str, Any]] = []
                for wid, plan_text in enumerate(chunk):
                    plan_idx = chunk_plan_indices[wid]
                    safe_instruction = safe_name(instruction)
                    bank_path = run_dir / f"bank_{safe_instruction}_p{plan_idx}_w{wid}.json"
                    score_path = run_dir / f"plan_scores_{safe_instruction}_p{plan_idx}_w{wid}.json"
                    traj_path = run_dir / f"traj_{safe_instruction}_p{plan_idx}_w{wid}.jsonl"
                    invalid_path = run_dir / f"invalid_{safe_instruction}_p{plan_idx}_w{wid}.jsonl"
                    stdout_path = run_dir / f"stdout_{safe_instruction}_p{plan_idx}_w{wid}.log"
                    write_single_instruction_bank(instruction=instruction, plan_text=plan_text, dst_path=bank_path)

                    env = os.environ.copy()
                    py_paths = [str(repo_root), str(repo_root / "env"), str(repo_root / "agent")]
                    existing_py_path = env.get("PYTHONPATH", "").strip()
                    if existing_py_path:
                        py_paths.append(existing_py_path)
                    env["PYTHONPATH"] = ";".join(py_paths)
                    env["STARDOJO_USE_SUPERIGOR"] = "1"
                    env["STARDOJO_SUBTASK_AS_TASK"] = "1"
                    env["STARDOJO_STRICT_SKILLS"] = "1"
                    env["STARDOJO_PLAN_ROUND_ROBIN"] = "0"
                    env["STARDOJO_PLAN_EXPLORE"] = "0"
                    env["STARDOJO_PLAN_BANK_PATH"] = str(bank_path)
                    env["STARDOJO_PLAN_SCORE_PATH"] = str(score_path)
                    env["STARDOJO_TRAJECTORY_LOG_PATH"] = str(traj_path)
                    env["STARDOJO_INVALID_STEP_LOG_PATH"] = str(invalid_path)

                    cmd = [
                        "py",
                        ".\\llm_env.py",
                        "--port",
                        str(args.base_port + wid),
                        "--task_name",
                        suite_name,
                        "--task_id",
                        str(task_id),
                        "--llm_config_path",
                        args.llm_config_path,
                        "--embed_config_path",
                        args.embed_config_path,
                    ]
                    if args.new_game:
                        cmd.append("--new_game")
                    print(
                        f"[WORKER-START] worker={wid} port={args.base_port + wid} "
                        f"plan_index={plan_idx} stdout_log={stdout_path}"
                    )
                    print(f"[WORKER-CMD] {' '.join(cmd)}")
                    p = subprocess.Popen(
                        cmd,
                        cwd=str(cwd),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    stream_state = start_stream_reader(
                        p, stdout_path, prefix=f"W{wid}:p{plan_idx}:port{args.base_port + wid}"
                    )
                    procs.append(p)
                    worker_meta.append(
                        {
                            "worker_id": wid,
                            "plan_index": plan_idx,
                            "traj_path": traj_path,
                            "stdout_path": stdout_path,
                            "plan_text": plan_text,
                            "suite_name": suite_name,
                            "task_id": task_id,
                            "instruction": instruction,
                            "cmd": cmd,
                            "env": env,
                            "stream_state": stream_state,
                        }
                    )
                    if wid < len(chunk) - 1 and args.stagger_start_sec > 0:
                        time.sleep(args.stagger_start_sec)

                for p, meta in zip(procs, worker_meta):
                    out = ""
                    last: Dict[str, Any] = {}
                    return_code = None
                    for attempt in range(args.launch_retries + 1):
                        proc = p
                        stream_state = meta["stream_state"]
                        log_path = meta["stdout_path"]
                        if attempt > 0:
                            time.sleep(2.0)
                            proc = subprocess.Popen(
                                meta["cmd"],
                                cwd=str(cwd),
                                env=meta["env"],
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                text=True,
                                bufsize=1,
                            )
                            log_path = meta["stdout_path"].with_name(
                                meta["stdout_path"].stem + f"_try{attempt}" + meta["stdout_path"].suffix
                            )
                            stream_state = start_stream_reader(
                                proc,
                                log_path,
                                prefix=f"W{meta['worker_id']}:p{meta['plan_index']}:try{attempt}",
                            )
                        try:
                            proc.wait(timeout=args.timeout_sec)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        out = stop_stream_reader(stream_state)
                        if proc.returncode is None:
                            out = (out or "") + "\n[TIMEOUT]"
                        return_code = proc.returncode
                        last = read_last_jsonl_row(meta["traj_path"])
                        if last:
                            break
                        print(
                            f"[LAUNCH-RETRY] worker={meta['worker_id']} plan_index={meta['plan_index']} "
                            f"attempt={attempt + 1}/{args.launch_retries + 1} returncode={return_code} "
                            f"log={log_path}"
                        )

                    if not last:
                        tail = tail_lines(out, n=40)
                        print(
                            f"[LAUNCH-ERROR] No trajectory row written after retries.\n"
                            f"instruction={meta['instruction']} plan_index={meta['plan_index']} worker={meta['worker_id']} "
                            f"returncode={return_code}\n"
                            f"stdout_log={meta['stdout_path']}\n"
                            f"stdout_tail:\n{tail}\n"
                        )
                        rows.append(
                            {
                                "suite_name": meta["suite_name"],
                                "task_id": meta["task_id"],
                                "instruction": meta["instruction"],
                                "plan_index": meta["plan_index"],
                                "worker_id": meta["worker_id"],
                                "plan_text": meta["plan_text"],
                                "success": False,
                                "episode_return": 0.0,
                                "progress_hits": 0,
                                "launch_error": True,
                            }
                        )
                        done_plan_keys.add((meta["instruction"], int(meta["plan_index"])))
                        print_live_metrics("[PROGRESS]")
                        continue
                    rows.append(
                        {
                            "suite_name": meta["suite_name"],
                            "task_id": meta["task_id"],
                            "instruction": meta["instruction"],
                            "plan_index": meta["plan_index"],
                            "worker_id": meta["worker_id"],
                            "plan_text": meta["plan_text"],
                            "success": bool(last.get("success", False)),
                            "episode_return": float(last.get("episode_return", 0.0) or 0.0),
                            "progress_hits": int(last.get("progress_hits", 0) or 0),
                            "launch_error": False,
                        }
                    )
                    done_plan_keys.add((meta["instruction"], int(meta["plan_index"])))
                    print_live_metrics("[PROGRESS]")

            processed += 1
            if args.checkpoint_every > 0 and processed % args.checkpoint_every == 0:
                write_outputs(rows, out_json, out_tsv, args.suite_name)
                print(f"[CHECKPOINT] processed={processed} rows={len(rows)}")
                print_live_metrics("[CHECKPOINT]")

    except KeyboardInterrupt:
        print("[INTERRUPTED] saving partial outputs...")
        write_outputs(rows, out_json, out_tsv, args.suite_name)
        print_live_metrics("[PARTIAL]")
        print(f"[PARTIAL] JSON: {out_json}")
        print(f"[PARTIAL] TSV:  {out_tsv}")
        return

    write_outputs(rows, out_json, out_tsv, args.suite_name)
    print_live_metrics("[DONE]")
    print(f"[DONE] JSON: {out_json}")
    print(f"[DONE] TSV:  {out_tsv}")
    print(f"[DONE] Episodes: {len(rows)}")


if __name__ == "__main__":
    main()
