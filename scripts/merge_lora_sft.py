#!/usr/bin/env python3
"""Publish a verified standalone BF16 model using ShoppingGRPO's LoRA merge."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def verify_standalone(model_dir):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    if (model_dir / "adapter_config.json").exists() or any(model_dir.glob("adapter_model*")):
        raise ValueError("The merged directory still contains PEFT adapter files.")
    if not any((model_dir / name).is_file() for name in (
        "model.safetensors", "model.safetensors.index.json",
    )):
        raise ValueError("The merged directory is missing the standalone safetensors checkpoint.")

    source = {"local_files_only": True, "trust_remote_code": True}
    model, loading_info = AutoModelForMultimodalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, output_loading_info=True,
        use_safetensors=True, **source,
    )
    failures = {
        key: loading_info[key]
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if loading_info.get(key)
    }
    if failures:
        raise ValueError(f"The standalone checkpoint did not load cleanly: {failures}")
    if not model.config.model_type.startswith("qwen3_5"):
        raise ValueError(f"Expected a Qwen3.5 model, got {model.config.model_type}.")
    del model

    processor = AutoProcessor.from_pretrained(str(model_dir), **source)
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": "验证模型"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if "验证模型" not in prompt or "<|im_start|>assistant" not in prompt:
        raise ValueError("The standalone processor cannot render the evaluation chat template.")


def merge_sft(shopping_grpo, base_model, adapter, output):
    base_model = base_model.resolve()
    adapter = adapter.resolve()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Choose a new output directory. Already exists: {output}")
    output = output.resolve()
    merge_script = shopping_grpo.resolve() / "scripts" / "merge_lora_adapter.py"
    if not merge_script.is_file():
        raise ValueError(f"ShoppingGRPO's merge script was not found: {merge_script}")
    if not (base_model / "config.json").is_file():
        raise ValueError(f"Pass the local base model snapshot used for training: {base_model}")
    if not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError(f"The LoRA adapter weights are missing: {adapter}")
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA":
        raise ValueError(f"Expected a LoRA adapter at {adapter}")
    training_base = config.get("base_model_name_or_path")
    if training_base:
        recorded_path = Path(training_base)
        if recorded_path.is_absolute() and recorded_path.is_dir() and not recorded_path.samefile(base_model):
            raise ValueError(f"The adapter was trained using a different base model directory: {recorded_path}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".merge-", dir=output.parent) as directory:
        staged = Path(directory) / "model"
        subprocess.run([
            sys.executable, "-B", "-u", str(merge_script),
            "--base-model", str(base_model), "--adapter", str(adapter),
            "--output", str(staged), "--bf16",
        ], check=True)
        verify_standalone(staged)

        manifest_path = staged / "merge_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update(
            output=str(output),
            standalone_load_verified=True,
            next_step="serve this standalone checkpoint for evaluation",
        )
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=os.environ.get("BASE_MODEL"))
    parser.add_argument("--shopping-grpo", type=Path, default=os.environ.get(
        "SHOPPING_GRPO_DIR", ROOT.parent / "shopping-grpo-longhorizon",
    ))
    output_dir = Path(os.environ.get("SFT_OUTPUT_DIR", ROOT / "outputs" / "sft"))
    parser.add_argument("--adapter", type=Path, default=output_dir / "adapter")
    parser.add_argument("--output", type=Path, default=output_dir / "merged")
    args = parser.parse_args()
    if args.base_model is None:
        parser.error("set BASE_MODEL or pass --base-model")
    try:
        output = merge_sft(args.shopping_grpo, args.base_model, args.adapter, args.output)
    except (ImportError, KeyError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Standalone model verified: {output}")


if __name__ == "__main__":
    main()
