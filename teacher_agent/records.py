"""The persisted raw record for one teacher collection attempt."""

from collections import Counter


RAW_SCHEMA_VERSION = "teacher-agent-raw-v1"

_TRAJECTORY_FIELDS = (
    "trajectory_id", "task_id", "model", "thinking", "limits", "created_at", "finished_at",
    "status", "done", "stop_reason", "termination_reason", "final_reward", "reward_valid",
    "tools", "messages",
)
_USAGE_FIELDS = (
    "prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens",
)


def _select(source, keys):
    return {key: source[key] for key in keys if key in source}


def _summarize_model_turns(turns):
    usage = Counter()
    models = set()
    for turn in turns:
        model = turn.get("model")
        if model:
            models.add(model)
        turn_usage = turn.get("usage") or {}
        usage.update({key: turn_usage[key] for key in _USAGE_FIELDS if type(turn_usage.get(key)) is int})
        reasoning_tokens = (turn_usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if type(reasoning_tokens) is int:
            usage["reasoning_tokens"] += reasoning_tokens
    return dict(usage), sorted(models)


def compact_trajectory(trajectory):
    """Keep the original dialogue, structured states, and the evidence needed to clean it."""
    record = {"schema_version": RAW_SCHEMA_VERSION, **_select(trajectory, _TRAJECTORY_FIELDS)}

    initial = trajectory.get("initial_result") or {}
    record.update(_select(initial, ("environment_version",)))
    if initial.get("observation_state") is not None:
        record["initial_observation"] = initial["observation_state"]

    record["steps"] = []
    for step in trajectory["steps"]:
        saved = _select(step, ("turn", "tool_call_id", "status", "action", "error"))
        observation = (step.get("environment_result") or {}).get("observation_state")
        if observation is not None:
            saved["observation_state"] = observation
        record["steps"].append(saved)

    terminal = trajectory.get("terminal_result") or {}
    detail = terminal.get("reward_detail") or {}
    record.update(_select(detail, ("reward_type", "reward_version", "purchase_success")))
    if terminal.get("purchase"):
        record["purchase"] = _select(terminal["purchase"], ("asin", "options", "price"))

    usage, models = _summarize_model_turns(trajectory.get("model_turns") or [])
    if usage:
        record["usage"] = usage
    if models and models != [record["model"]]:
        record["served_models"] = models

    for key in ("error", "release_error"):
        if trajectory.get(key):
            record[key] = trajectory[key]
    if trajectory.get("release_error"):
        record["released"] = False
    elif trajectory.get("release_result") is not None:
        record["released"] = True
    return record
