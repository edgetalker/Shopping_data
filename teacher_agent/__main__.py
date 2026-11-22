"""Command-line entry point for collecting teacher trajectories."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
from threading import Event, current_thread, main_thread

from .clients import DeepSeekClient, ShopClient
from .data_paths import RAW_TRAJECTORIES
from .records import compact_trajectory
from .rollout import collect_for_task


def _task_id(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("task ID must be non-negative")
    return number


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _read_tasks(path):
    ids = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                task_id = json.loads(line)["task_id"]
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{number} is missing a valid task_id row") from exc
            if type(task_id) is not int or task_id < 0 or task_id in seen:
                raise ValueError(f"{path}:{number} has an invalid or duplicate task_id")
            seen.add(task_id)
            ids.append(task_id)
    return ids


def _completed_tasks(stream):
    stream.seek(0)
    completed = set()
    for line in stream:
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("done") is True and row.get("status") == "terminal":
            completed.add(row["task_id"])
    return completed


def _write_trajectory(output, trajectory):
    record = compact_trajectory(trajectory)
    output.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    output.flush()
    os.fsync(output.fileno())
    print(
        f"task_id={trajectory['task_id']} status={trajectory['status']} "
        f"reason={trajectory['termination_reason']} reward={trajectory['final_reward']} "
        f"steps={trajectory['steps_executed']}",
        flush=True,
    )
    errors = [key for key in ("error", "release_error") if trajectory[key]]
    for key in errors:
        print(f"task_id={trajectory['task_id']} {key}: {trajectory[key]['message']}", file=sys.stderr)
    if trajectory["status"] == "interrupted":
        return 130
    return 1 if errors else 0


def _collect_batch(args, api_key, task_ids, output, stop_requested):
    def run_task(task_id):
        model = DeepSeekClient(
            api_key=api_key,
            model=args.model,
            base_url=args.deepseek_base_url,
            thinking=not args.no_thinking,
            max_tokens=args.max_tokens,
        )
        return collect_for_task(
            task_id, model, ShopClient(base_url=args.env_url),
            max_steps=args.max_steps, max_invalid_calls=args.max_invalid_calls,
            stop_requested=stop_requested,
        )

    pending = iter(task_ids)
    in_flight = set()
    status = 0
    with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="teacher") as pool:
        while True:
            # Keep the queue bounded so a failure or interrupt stops new work immediately.
            while not status and not stop_requested.is_set() and len(in_flight) < args.workers:
                task_id = next(pending, None)
                if task_id is None:
                    break
                in_flight.add(pool.submit(run_task, task_id))
            if not in_flight:
                break
            completed, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in completed:
                status = max(status, _write_trajectory(output, future.result()))
    return 130 if stop_requested.is_set() else status


def _collect(args, api_key, stop_requested):
    task_ids = [args.task_id]
    if args.tasks is not None:
        if args.tasks.resolve() == args.output.resolve():
            raise ValueError("The task list and trajectory output must be different files")
        task_ids = _read_tasks(args.tasks)
    if not task_ids:
        raise ValueError("The task list is empty")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a+", encoding="utf-8") as output:
        try:
            fcntl.flock(output, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another collector is writing to {args.output}") from exc
        output.seek(0, os.SEEK_END)
        if output.tell():
            with args.output.open("rb") as check:
                check.seek(-1, os.SEEK_END)
                if check.read(1) != b"\n":
                    raise ValueError(f"{args.output} ends with an incomplete JSONL line")
        completed = _completed_tasks(output) if args.resume else set()
        pending = [task_id for task_id in task_ids if task_id not in completed][: args.limit]
        if not pending:
            print("No pending tasks")
            return 0
        return _collect_batch(args, api_key, pending, output, stop_requested)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Collect ShopSimulator trajectories with DeepSeek.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--task-id", type=_task_id, help="one original environment task ID")
    source.add_argument("--tasks", type=Path, help="JSONL task list containing task_id")
    parser.add_argument("--output", type=Path, default=RAW_TRAJECTORIES, help="raw trajectory JSONL")
    parser.add_argument("--limit", type=_positive, help="maximum tasks to run this invocation")
    parser.add_argument(
        "--workers", type=_positive, choices=range(1, 9), metavar="N", default=1,
        help="parallel ShopSimulator sessions (1–8, default 1)",
    )
    parser.add_argument("--resume", action="store_true", help="skip IDs with a saved environment terminal")
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"))
    parser.add_argument(
        "--deepseek-base-url", default=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    )
    parser.add_argument("--env-url", default=os.environ.get("SHOP_ENV_URL", "http://127.0.0.1:5700"))
    parser.add_argument("--no-thinking", action="store_true", help="disable DeepSeek thinking mode")
    parser.add_argument("--max-tokens", type=_positive, default=8192, help="maximum model output per turn")
    parser.add_argument("--max-steps", type=_positive, default=35, help="maximum executed shop actions")
    parser.add_argument("--max-invalid-calls", type=_positive, default=3, help="consecutive rejected tool calls")
    args = parser.parse_args(argv)
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        parser.error("Set DEEPSEEK_API_KEY before collecting trajectories")

    stop_requested = Event()
    handle_signals = current_thread() is main_thread()
    if handle_signals:
        def request_stop(_signum, _frame):
            stop_requested.set()

        previous_sigint = signal.signal(signal.SIGINT, request_stop)
    try:
        return _collect(args, api_key, stop_requested)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as exc:
        print(f"Collection error: {exc}", file=sys.stderr)
        return 1
    finally:
        if handle_signals:
            signal.signal(signal.SIGINT, previous_sigint)


if __name__ == "__main__":
    sys.exit(main())
