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


_STEP_RE = re.compile(r"\bStep\s+(\d+)\b", re.IGNORECASE)


def start_stream_reader(
    proc: subprocess.Popen,
    log_path: Path,
    prefix: str,
    echo: bool = False,
    step_progress: bool = False,
    step_meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    tail = deque(maxlen=160)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = log_path.open("w", encoding="utf-8", errors="ignore")

    def _reader() -> None:
        if proc.stdout is None:
            return
        stream = proc.stdout
        # In text mode on Windows, parent may decode with cp1251 and crash on UTF-8 bytes.
        # Read bytes when available and decode safely.
        if hasattr(stream, "buffer"):
            source = stream.buffer
            while True:
                raw = source.readline()
                if not raw:
                    break
                try:
                    line = raw.decode("utf-8")
                except Exception:
                    line = raw.decode("utf-8", errors="replace")
                fh.write(line)
                fh.flush()
                line_s = line.rstrip("\n")
                tail.append(line_s)
                if step_progress:
                    m = _STEP_RE.search(line_s)
                    if m:
                        step_val = int(m.group(1))
                        if step_meta is not None:
                            prev = int(step_meta.get("last_step", -1))
                            if step_val != prev:
                                step_meta["last_step"] = step_val
                                print(
                                    f"[STEP] w={step_meta.get('worker_id')} "
                                    f"i={step_meta.get('instruction_ordinal', 0)} "
                                    f"p={step_meta.get('plan_index')} "
                                    f"port={step_meta.get('port')} step={step_val}"
                                )
                if echo:
                    print(f"[{prefix}] {line}", end="")
            return

        for line in stream:
            if not isinstance(line, str):
                try:
                    line = line.decode("utf-8", errors="replace")
                except Exception:
                    line = str(line)
            fh.write(line)
            fh.flush()
            line_s = line.rstrip("\n")
            tail.append(line_s)
            if step_progress:
                m = _STEP_RE.search(line_s)
                if m:
                    step_val = int(m.group(1))
                    if step_meta is not None:
                        prev = int(step_meta.get("last_step", -1))
                        if step_val != prev:
                            step_meta["last_step"] = step_val
                            print(
                                f"[STEP] w={step_meta.get('worker_id')} "
                                f"p={step_meta.get('plan_index')} "
                                f"port={step_meta.get('port')} step={step_val}"
                            )
            if echo:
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
        description="Run fixed-plan episodes per instruction with checkpoint/resume."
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
    parser.add_argument("--worker_runtime", default="multitask", choices=["multitask", "single"])
    parser.add_argument("--image_obs", type=int, default=0, help="Worker runtime image input mode.")
    parser.add_argument("--zero_shot", type=int, default=1, help="Worker runtime zero-shot mode.")
    parser.add_argument("--needs_pausing", type=int, default=0, help="Worker runtime pause/resume around planning.")
    parser.add_argument("--max_steps_override", type=int, default=0, help="Override per-episode max steps in worker; 0=default by task difficulty.")
    parser.add_argument("--pass_config_paths", type=int, default=0, help="Pass llm/embed config args to workers.")
    parser.add_argument("--max_instructions", type=int, default=0, help="0 = all")
    parser.add_argument("--base_port", type=int, default=6000)
    parser.add_argument("--batch_size", type=int, default=4, help="How many workers/plans to run in parallel per instruction.")
    parser.add_argument("--stream_worker_logs", type=int, default=0, help="1=print live worker stdout, 0=quiet (logs still saved to files).")
    parser.add_argument("--worker_step_progress", type=int, default=1, help="1=show compact per-worker step progress, 0=off.")
    parser.add_argument("--mix_instructions_in_batch", type=int, default=1, help="1=fill batches from multiple instructions when possible.")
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
    jobs: List[Dict[str, Any]] = []
    picked_instructions = 0
    instruction_order: Dict[str, int] = {}
    for instruction in plan_instructions:
        if args.max_instructions > 0 and picked_instructions >= args.max_instructions:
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

        pending_plan_indices = [
            idx for idx in range(len(chosen_plans_all)) if (instruction, idx) not in done_plan_keys
        ]
        if not pending_plan_indices:
            print(
                f"[SKIP-DONE] instruction={instruction} suite={suite_name} "
                f"plans_total={len(chosen_plans_all)}"
            )
            continue

        print(
            f"[INSTRUCTION] suite={suite_name} task_id={task_id} instruction={instruction} "
            f"plans_total={len(chosen_plans_all)} pending={len(pending_plan_indices)}"
        )
        if instruction not in instruction_order:
            instruction_order[instruction] = len(instruction_order) + 1
        for plan_idx in pending_plan_indices:
            jobs.append(
                {
                    "suite_name": suite_name,
                    "task_id": int(task_id),
                    "instruction": instruction,
                    "instruction_ordinal": int(instruction_order[instruction]),
                    "plan_index": int(plan_idx),
                    "plan_text": chosen_plans_all[plan_idx],
                }
            )
        picked_instructions += 1

    if int(args.mix_instructions_in_batch) != 0:
        # Round-robin across instructions so batches stay filled by diverse tasks.
        by_instruction: Dict[str, List[Dict[str, Any]]] = {}
        order: List[str] = []
        for j in jobs:
            ins = str(j["instruction"])
            if ins not in by_instruction:
                by_instruction[ins] = []
                order.append(ins)
            by_instruction[ins].append(j)
        mixed_jobs: List[Dict[str, Any]] = []
        while True:
            made_progress = False
            for ins in order:
                bucket = by_instruction.get(ins, [])
                if bucket:
                    mixed_jobs.append(bucket.pop(0))
                    made_progress = True
            if not made_progress:
                break
        jobs = mixed_jobs
    else:
        # Keep jobs grouped by instruction order if requested.
        jobs = sorted(jobs, key=lambda j: (j["instruction"], j["plan_index"]))
    total_candidates = len(jobs)
    total_instruction_count = max(1, len(instruction_order))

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
        batch_size = max(1, int(args.batch_size))
        for batch_start in range(0, len(jobs), batch_size):
            chunk_jobs = jobs[batch_start: batch_start + batch_size]
            chunk_instructions = sorted({j["instruction"] for j in chunk_jobs})
            if int(args.mix_instructions_in_batch) != 0:
                print(
                    f"[BATCH] jobs {batch_start + 1}-{batch_start + len(chunk_jobs)} / {len(jobs)} "
                    f"instructions={len(chunk_instructions)}"
                )
            else:
                only_instruction = chunk_instructions[0] if chunk_instructions else "n/a"
                print(
                    f"[BATCH] instruction={only_instruction} "
                    f"jobs {batch_start + 1}-{batch_start + len(chunk_jobs)} / {len(jobs)}"
                )

            procs: List[subprocess.Popen] = []
            worker_meta: List[Dict[str, Any]] = []
            for wid, job in enumerate(chunk_jobs):
                    instruction = str(job["instruction"])
                    suite_name = str(job["suite_name"])
                    task_id = int(job["task_id"])
                    instruction_ordinal = int(job.get("instruction_ordinal", 0))
                    plan_idx = int(job["plan_index"])
                    plan_text = str(job["plan_text"])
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
                    env.setdefault("PYTHONUTF8", "1")
                    env.setdefault("PYTHONIOENCODING", "utf-8")
                    env["STARDOJO_USE_SUPERIGOR"] = "1"
                    env["STARDOJO_SUBTASK_AS_TASK"] = "1"
                    env["STARDOJO_STRICT_SKILLS"] = "1"
                    env["STARDOJO_PLAN_ROUND_ROBIN"] = "0"
                    env["STARDOJO_PLAN_EXPLORE"] = "0"
                    env["STARDOJO_PLAN_BANK_PATH"] = str(bank_path)
                    env["STARDOJO_PLAN_SCORE_PATH"] = str(score_path)
                    env["STARDOJO_TRAJECTORY_LOG_PATH"] = str(traj_path)
                    env["STARDOJO_INVALID_STEP_LOG_PATH"] = str(invalid_path)
                    env.setdefault("STARDOJO_OBS_V2_ONLY", "1")
                    env.setdefault("STARDOJO_LLM_RETRIES", "1")
                    env.setdefault("STARDOJO_POST_ACTION_WAIT", "0.3")

                    if args.worker_runtime == "multitask":
                        task_params = json.dumps([{"type": suite_name, "id": int(task_id)}], ensure_ascii=False)
                        cmd = [
                            "py",
                            ".\\llm_env_multi_tasks_parallel.py",
                            "--parallel_numb",
                            "1",
                            "--start_port",
                            str(args.base_port + wid),
                            "--image_obs",
                            str(int(args.image_obs)),
                            "--zero_shot",
                            str(int(args.zero_shot)),
                            "--needs_pausing",
                            str(int(args.needs_pausing)),
                            "--task_params",
                            task_params,
                            "--max_steps_override",
                            str(int(args.max_steps_override)),
                        ]
                        if int(args.pass_config_paths) != 0:
                            cmd.extend(
                                [
                                    "--llm_config",
                                    args.llm_config_path,
                                    "--embed_config",
                                    args.embed_config_path,
                                ]
                            )
                    else:
                        cmd = [
                            "py",
                            ".\\llm_env.py",
                            "--port",
                            str(args.base_port + wid),
                            "--task_name",
                            suite_name,
                            "--task_id",
                            str(task_id),
                        ]
                        if int(args.pass_config_paths) != 0:
                            cmd.extend(
                                [
                                    "--llm_config_path",
                                    args.llm_config_path,
                                    "--embed_config_path",
                                    args.embed_config_path,
                                ]
                            )
                        if args.new_game:
                            cmd.append("--new_game")
                    if int(args.stream_worker_logs) != 0:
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
                    step_meta = {
                        "worker_id": wid,
                        "instruction_ordinal": instruction_ordinal,
                        "plan_index": plan_idx,
                        "port": args.base_port + wid,
                        "last_step": -1,
                    }
                    stream_state = start_stream_reader(
                        p,
                        stdout_path,
                        prefix=f"W{wid}:p{plan_idx}:port{args.base_port + wid}",
                        echo=bool(int(args.stream_worker_logs)),
                        step_progress=bool(int(args.worker_step_progress)),
                        step_meta=step_meta,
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
                            "instruction_ordinal": instruction_ordinal,
                            "cmd": cmd,
                            "env": env,
                            "stream_state": stream_state,
                            "step_meta": step_meta,
                            "launch_ts": time.time(),
                        }
                    )
                    if wid < len(chunk_jobs) - 1 and args.stagger_start_sec > 0:
                        time.sleep(args.stagger_start_sec)

            for proc_idx, (p, meta) in enumerate(zip(procs, worker_meta)):
                    out = ""
                    last: Dict[str, Any] = {}
                    return_code = None
                    for attempt in range(args.launch_retries + 1):
                        proc = p
                        stream_state = meta["stream_state"]
                        log_path = meta["stdout_path"]
                        step_meta = meta.get("step_meta", {})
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
                            step_meta = {
                                "worker_id": meta["worker_id"],
                                "instruction_ordinal": int(meta.get("instruction_ordinal", 0)),
                                "plan_index": meta["plan_index"],
                                "port": args.base_port + meta["worker_id"],
                                "last_step": -1,
                            }
                            stream_state = start_stream_reader(
                                proc,
                                log_path,
                                prefix=f"W{meta['worker_id']}:p{meta['plan_index']}:try{attempt}",
                                echo=bool(int(args.stream_worker_logs)),
                                step_progress=bool(int(args.worker_step_progress)),
                                step_meta=step_meta,
                            )
                            p = proc
                            procs[proc_idx] = proc
                            meta["launch_ts"] = time.time()
                            meta["step_meta"] = step_meta
                        wait_started = time.time()
                        last_heartbeat = 0.0
                        while True:
                            rc = proc.poll()
                            now = time.time()
                            if rc is not None:
                                break
                            elapsed_wait = now - wait_started
                            if elapsed_wait >= float(args.timeout_sec):
                                proc.kill()
                                proc.wait()
                                break
                            if now - last_heartbeat >= 15.0:
                                last_heartbeat = now
                                statuses: List[str] = []
                                for j, pm in enumerate(procs):
                                    m = worker_meta[j]
                                    sm = m.get("step_meta", {})
                                    w_step = int(sm.get("last_step", -1))
                                    alive = 1 if pm.poll() is None else 0
                                    run_sec = max(1e-6, now - float(m.get("launch_ts", now)))
                                    sps = ((w_step + 1) / run_sec) if w_step >= 0 else 0.0
                                    inst_no = int(m.get("instruction_ordinal", 0))
                                    statuses.append(
                                        f"w{m['worker_id']}:i{inst_no}/{total_instruction_count}:"
                                        f"step={w_step}:sps={sps:.2f}:alive={alive}"
                                    )
                                print(f"[BATCH-WAIT] {' | '.join(statuses)}")
                            time.sleep(1.0)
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
