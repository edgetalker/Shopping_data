"""Export strictly accepted shopping trajectories for the ShoppingGRPO SFT loader."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .data_paths import RAW_TRAJECTORIES, SFT_TRAIN_DATA, TASKS_DIR
from .shop import SYSTEM_PROMPT, TOOLS, render_observation, tool_to_action


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number} contains invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number} must contain a JSON object")
            yield row


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        with temporary_path.open("w", encoding="utf-8") as stream:
            for row in rows:
                # Escape Unicode line separators as the trainer uses str.splitlines().
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        temporary_path.replace(path)


def _task_id(row):
    task_id = row.get("task_id")
    if type(task_id) is not int or task_id < 0:
        raise ValueError(f"invalid task ID {task_id!r}")
    return task_id


def _holdout_ids(path):
    ids = set()
    for row in read_jsonl(path):
        task_id = _task_id(row)
        if task_id in ids:
            raise ValueError(f"duplicate task ID {task_id} in {path}")
        ids.add(task_id)
    if not ids:
        raise ValueError(f"holdout task list is empty: {path}")
    return ids


def _is_gold(row):
    return (
        row.get("status") == "terminal"
        and row.get("done") is True
        and row.get("reward_type") == "gold_purchase"
        and row.get("reward_valid") is True
        and row.get("purchase_success") is True
        and row.get("final_reward") == 1.0
        and row.get("released") is True
        and not row.get("error")
        and not row.get("release_error")
    )


def _action_only_messages(row, steps):
    messages = row["messages"]
    expected_roles = ["system", "user"] + ["assistant", "tool"] * len(steps)
    if [message["role"] for message in messages] != expected_roles:
        raise ValueError("expected a single assistant call and tool reply per step")
    if messages[0]["content"] != SYSTEM_PROMPT or row["tools"] != TOOLS:
        raise ValueError("system prompt or tool definitions differ from the current agent")
    state = row["initial_observation"]
    if not messages[1]["content"].startswith("购物任务\n") or not messages[1]["content"].endswith(
        "\n\n当前页面\n" + render_observation(state)
    ):
        raise ValueError("initial message does not match the recorded page")

    exported = [{"role": message["role"], "content": message["content"]} for message in messages[:2]]
    call_ids = set()
    for turn, (step, assistant, reply) in enumerate(zip(steps, messages[2::2], messages[3::2]), 1):
        call, = assistant["tool_calls"]
        call_id = call["id"]
        if (
            not isinstance(call_id, str)
            or not call_id
            or call_id in call_ids
            or call["type"] != "function"
            or call_id != step["tool_call_id"]
            or call_id != reply["tool_call_id"]
            or step["turn"] != turn
        ):
            raise ValueError(f"tool call and reply do not align at step {turn}")
        call_ids.add(call_id)

        action = tool_to_action(call, state)
        if action != step["action"]:
            raise ValueError(f"tool call differs from the executed action at step {turn}")
        state = step["observation_state"]
        last = turn == len(steps)
        if (action == "click[buy now]") != last or (state["page_type"] == "terminal") != last:
            raise ValueError("expected exactly one purchase action at the end of the trajectory")
        content = reply["content"]
        if not isinstance(content, str) or not content or (not last and content != render_observation(state)):
            raise ValueError(f"tool reply does not match the recorded page at step {turn}")

        function = call["function"]
        exported.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": function["name"], "arguments": function["arguments"]},
            }],
        })
        exported.append({"role": "tool", "tool_call_id": call_id, "content": content})
    return exported


def export_sft(raw, dev_tasks, final_tasks, output):
    if output.resolve() in {path.resolve() for path in (raw, dev_tasks, final_tasks)}:
        raise ValueError("the SFT output must be separate from the raw and holdout inputs")
    holdout_ids = _holdout_ids(dev_tasks) | _holdout_ids(final_tasks)
    selected = {}
    stats = Counter()
    for row in read_jsonl(raw):
        stats["raw_rows"] += 1
        if not _is_gold(row):
            stats["other_outcomes"] += 1
            continue
        task_id = _task_id(row)
        try:
            steps = row["steps"]
            statuses = {step["status"] for step in steps}
            if statuses and statuses <= {"executed", "rejected", "skipped"} and statuses != {"executed"}:
                stats["recovery_candidates"] += 1
                continue
            if statuses != {"executed"}:
                raise ValueError("missing steps or unexpected execution status")
            if task_id in holdout_ids:
                raise ValueError("eligible training task overlaps the development or Final-200 set")
            trajectory_id = row["trajectory_id"]
            if not isinstance(trajectory_id, str) or not trajectory_id:
                raise ValueError("missing trajectory ID")
            messages = _action_only_messages(row, steps)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"task {task_id}: {exc}") from exc
        if task_id in selected:
            stats["duplicate_attempts"] += 1
            continue

        selected[task_id] = {
            "task_id": task_id,
            "trajectory_id": trajectory_id,
            "messages": messages,
            "tools": row["tools"],
        }
        stats["tool_calls"] += len(steps)

    if not selected:
        raise ValueError("the input contains no eligible SFT trajectories")
    write_jsonl(output, (selected[task_id] for task_id in sorted(selected)))
    stats["training_rows"] = len(selected)
    return dict(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_TRAJECTORIES)
    parser.add_argument("--dev-tasks", type=Path, default=TASKS_DIR / "teacher_dev_tasks.jsonl")
    parser.add_argument("--final-tasks", type=Path, default=TASKS_DIR / "final_200_tasks.jsonl")
    parser.add_argument("--output", type=Path, default=SFT_TRAIN_DATA)
    args = parser.parse_args()
    try:
        stats = export_sft(args.raw, args.dev_tasks, args.final_tasks, args.output)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"output": str(args.output), **stats}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
