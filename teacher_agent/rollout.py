"""Run a teacher episode and retain its messages and environment responses."""

from datetime import datetime, timezone
from uuid import uuid4

from .shop import SYSTEM_PROMPT, TOOLS, ToolCallError, render_observation, tool_to_action


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _assistant_message(response):
    choice = response["choices"][0]
    source = choice["message"]
    assistant = {"role": "assistant", "content": source.get("content")}
    if source.get("reasoning_content") is not None:
        assistant["reasoning_content"] = source["reasoning_content"]

    calls = source.get("tool_calls") or []
    if not isinstance(calls, list):
        raise ValueError("DeepSeek tool_calls must be a list")
    if calls:
        seen = set()
        assistant["tool_calls"] = []
        for call in calls:
            call_id = call["id"]
            if not isinstance(call_id, str) or not call_id or call_id in seen:
                raise ValueError("DeepSeek returned a missing or duplicate tool call ID")
            if call.get("type") != "function":
                raise ValueError("DeepSeek returned an unsupported tool call type")
            function = call["function"]
            name, arguments = function.get("name"), function.get("arguments")
            if not isinstance(name, str) or not isinstance(arguments, str):
                raise ValueError("DeepSeek returned a malformed function call")
            seen.add(call_id)
            assistant["tool_calls"].append({
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            })
    return assistant, choice["finish_reason"]


def _set_terminal(trajectory, result, stop_reason):
    trajectory["terminal_result"] = result
    if result.get("done") is not True:
        raise ValueError("Expected a terminal response from ShopSimulator")
    trajectory.update(
        status="terminal",
        done=True,
        stop_reason=stop_reason,
        termination_reason=result.get("termination_reason") or "environment_done",
        final_reward=result["reward"],
        reward_valid=result.get("reward_valid"),
    )


def _tool_message(call, content):
    return {"role": "tool", "tool_call_id": call["id"], "content": content}


def _check_stop(stop_requested):
    if stop_requested is not None and stop_requested.is_set():
        raise KeyboardInterrupt


def collect_for_task(task_id, model, env, *, max_steps=35, max_invalid_calls=3, stop_requested=None):
    """Collect one task. Always release the slot and return partial traces on failure."""
    if max_steps < 1 or max_invalid_calls < 1:
        raise ValueError("Step and invalid-call limits must be positive")
    trajectory = {
        "trajectory_id": str(uuid4()),
        "task_id": task_id,
        "model": model.model,
        "thinking": model.thinking,
        "limits": {"max_steps": max_steps, "max_invalid_calls": max_invalid_calls},
        "created_at": _timestamp(),
        "status": "running",
        "done": False,
        "stop_reason": None,
        "termination_reason": None,
        "final_reward": None,
        "reward_valid": None,
        "initial_result": None,
        "tools": TOOLS,
        "messages": [],
        "model_turns": [],
        "steps": [],
        "terminal_result": None,
        "release_result": None,
        "error": None,
        "release_error": None,
    }
    messages = trajectory["messages"]
    executed = 0
    invalid_streak = 0
    stage = "environment_reset"
    try:
        _check_stop(stop_requested)
        initial = env.reset(task_id)
        trajectory["initial_result"] = initial
        state = initial["observation_state"]
        observation = render_observation(state)
        instruction = initial["instruction"]
        messages.extend([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"购物任务\n{instruction}\n\n当前页面\n{observation}"},
        ])

        while not trajectory["done"]:
            _check_stop(stop_requested)
            stage = "model_request"
            response = model.complete(messages, TOOLS)
            turn = {
                "message_index": len(messages),
                "response_id": response.get("id"),
                "model": response.get("model"),
                "usage": response.get("usage"),
            }
            trajectory["model_turns"].append(turn)
            stage = "model_response"
            try:
                assistant, finish_reason = _assistant_message(response)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                turn["raw_response"] = response
                raise ValueError("Malformed DeepSeek response") from exc
            messages.append(assistant)
            turn["finish_reason"] = finish_reason
            calls = assistant.get("tool_calls", [])
            if finish_reason not in {"tool_calls", "stop"} or not calls:
                reason = (
                    "model_no_tool_call" if finish_reason in {"stop", "tool_calls"}
                    else f"model_{finish_reason}"
                )
                trajectory.update(status="incomplete", stop_reason=reason, termination_reason=reason)
                break

            _check_stop(stop_requested)
            call = calls[0]
            step = {
                "turn": len(trajectory["model_turns"]),
                "tool_call_id": call["id"],
                "tool_name": call["function"]["name"],
            }
            trajectory["steps"].append(step)
            stage = "tool_validation"
            result = None
            try:
                action = tool_to_action(call, state)
            except ToolCallError as exc:
                invalid_streak += 1
                step.update(status="rejected", error=str(exc))
                content = f"工具请求未执行：{exc}\n\n当前页面\n{observation}"
            else:
                invalid_streak = 0
                step.update(status="sent", action=action)
                stage = "environment_step"
                result = env.step(action)
                executed += 1
                step.update(status="executed", environment_result=result)
                if type(result.get("done")) is not bool:
                    raise ValueError("ShopSimulator step is missing a boolean done field")
                if result["done"]:
                    _set_terminal(trajectory, result, "environment_done")
                    content = "环境已结束当前购物任务。"
                else:
                    state = result["observation_state"]
                    observation = render_observation(state)
                    content = observation
            messages.append(_tool_message(call, content))

            for skipped in calls[1:]:
                trajectory["steps"].append({
                    "turn": step["turn"],
                    "tool_call_id": skipped["id"],
                    "tool_name": skipped["function"]["name"],
                    "status": "skipped",
                })
                messages.append(_tool_message(
                    skipped, "本轮只处理第一个调用。请根据最新页面重新选择动作。"
                ))

            if trajectory["done"]:
                break
            _check_stop(stop_requested)
            stage = "environment_terminate"
            if invalid_streak >= max_invalid_calls:
                _set_terminal(
                    trajectory, env.terminate("repeat_loop"), "consecutive_invalid_tool_calls"
                )
            elif executed >= max_steps or (result and result.get("over") is True):
                _set_terminal(trajectory, env.terminate("max_steps"), "step_limit")
    except KeyboardInterrupt:
        trajectory.update(status="interrupted", stop_reason="interrupted", termination_reason="interrupted")
    except Exception as exc:
        trajectory.update(
            status="error",
            stop_reason=stage,
            termination_reason=stage,
            error={"type": type(exc).__name__, "message": str(exc)},
        )
    finally:
        try:
            trajectory["release_result"] = env.release()
        except Exception as exc:
            trajectory["release_error"] = {"type": type(exc).__name__, "message": str(exc)}
        trajectory["steps_executed"] = executed
        trajectory["finished_at"] = _timestamp()
    return trajectory
