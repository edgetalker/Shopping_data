"""Audit the ShoppingGRPO SFT loader with the actual Qwen3.5 processor."""

import argparse
from itertools import groupby
import json
from math import ceil
from pathlib import Path
from statistics import median

from .data_paths import SFT_TRAIN_DATA
from .export_sft import read_jsonl, write_jsonl


def _check_targets(row, example, tokenizer, ignore_index):
    calls = [
        message["tool_calls"][0]["function"]
        for message in row["messages"]
        if message["role"] == "assistant"
    ]
    targets = [
        tokenizer.decode(list(span), skip_special_tokens=False, clean_up_tokenization_spaces=False)
        for supervised, span in groupby(example["labels"], key=lambda token: token != ignore_index)
        if supervised
    ]
    task_id = row["task_id"]
    if len(targets) != len(calls) or not calls or calls[-1]["name"] != "buy_now":
        raise ValueError(f"task {task_id}: supervised turns do not match the recorded calls and purchase")

    for turn, (target, call) in enumerate(zip(targets, calls), 1):
        parameters = "".join(
            f"<parameter={name}>\n{value}\n</parameter>\n"
            for name, value in json.loads(call["arguments"]).items()
        )
        expected_call = f"<tool_call>\n<function={call['name']}>\n{parameters}</function>\n</tool_call>"
        prefix, found, suffix = target.partition(expected_call)
        # The tokenizer can place a template boundary token inside the supervised span.
        for marker in ("<|im_start|>assistant", "<think>", "</think>"):
            prefix = prefix.replace(marker, "")
        if not found or prefix.strip() or suffix.strip() != "<|im_end|>":
            raise ValueError(
                f"task {task_id} step {turn}: incomplete tool call or unexpected text in labels"
            )

    return len(calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Qwen3.5 model directory or Hugging Face model ID")
    parser.add_argument("--train", type=Path, default=SFT_TRAIN_DATA)
    parser.add_argument("--max-length", type=int, default=24576)
    parser.add_argument("--smoke-output", type=Path, help="write the eight longest examples for one GPU update")
    args = parser.parse_args()
    if args.max_length < 1:
        parser.error("--max-length must be positive")
    if args.smoke_output and args.smoke_output.resolve() == args.train.resolve():
        parser.error("--smoke-output must be separate from --train")

    try:
        from shopping_grpo.evaluation.artifacts import ArtifactError
        from shopping_grpo.evaluation.blind_guard import guard_blind_final
        from shopping_grpo.training.sft.dataset import IGNORE_INDEX, load_supervised_examples
        from transformers import AutoProcessor
    except ImportError as exc:
        raise SystemExit("Run with the ShoppingGRPO Python environment after uv sync --locked --extra sft.") from exc

    try:
        guard_blind_final([args.train], allowed=False)
        rows = list(read_jsonl(args.train))
        by_task = {row["task_id"]: row for row in rows}
        if not rows or len(by_task) != len(rows):
            raise ValueError("the training dataset must contain unique task IDs")

        processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
        tokenizer = processor.tokenizer
        examples, stats = load_supervised_examples(
            args.train, tokenizer=tokenizer, chat_template=processor, max_length=args.max_length,
        )
        missing = sorted(by_task.keys() - {example["task_id"] for example in examples})
        if stats["dropped"] or missing:
            raise ValueError(
                f"ShoppingGRPO dropped {stats['dropped']} samples at max_length={args.max_length}. "
                f"Check sequence lengths and template boundaries for task IDs: {missing}"
            )

        tool_calls = sum(
            _check_targets(by_task[example["task_id"]], example, tokenizer, IGNORE_INDEX)
            for example in examples
        )
        supervised_tokens = sum(
            label != IGNORE_INDEX for example in examples for label in example["labels"]
        )
        lengths = sorted(len(example["input_ids"]) for example in examples)
        stats.update(
            tool_calls=tool_calls,
            supervised_tokens=supervised_tokens,
            length_p50=median(lengths),
            length_p95=lengths[ceil(0.95 * len(lengths)) - 1],
            length_max=lengths[-1],
        )
        if args.smoke_output:
            longest = sorted(
                examples, key=lambda example: (-len(example["input_ids"]), example["task_id"])
            )[:8]
            write_jsonl(args.smoke_output, (by_task[example["task_id"]] for example in longest))
            stats.update(smoke_output=str(args.smoke_output), smoke_rows=len(longest))
    except (ArtifactError, KeyError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(stats, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
