"""CUDA recipe: SFT on public examples, then DPO against the frozen SFT adapter."""

import argparse
import json
import re
from pathlib import Path


def mathdial_example(row):
    """Select a teacher question with its preceding public dialogue context."""
    context = row["question"]
    for turn in row["conversation"].split("|EOM|"):
        speaker, separator, content = turn.strip().partition(":")
        if not separator:
            continue
        content = re.sub(r"^\s*\([^)]*\)\s*", "", content).strip()
        if speaker == "Teacher" and content.endswith("?"):
            return {"prompt": [{"role": "user", "content": context}],
                    "completion": [{"role": "assistant", "content": content}]}
        context += "\n" + turn.strip()
    return None


def train(args):
    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset, load_dataset
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise SystemExit("CUDA training requires a visible NVIDIA GPU.")
    def rows(name):
        with (args.data / f"{name}.jsonl").open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]

    supervised = [{"prompt": r["messages"][:-1], "completion": r["messages"][-1:]}
                  for r in rows("sft_transfer_coach")]
    if args.mathdial_count:
        data = load_dataset("eth-nlped/mathdial", split="train", revision=args.mathdial_revision)
        added = 0
        for row in data.shuffle(seed=args.seed):
            example = mathdial_example(row)
            if example:
                supervised.append(example)
                added += 1
                if added == args.mathdial_count:
                    break
        if added != args.mathdial_count:
            raise ValueError("Requested more MathDial questions than the train split supplied")
    preferences = [{k: r[k] for k in ("prompt", "chosen", "rejected")}
                   for r in rows("dpo_socratic_vs_spoiler")]
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model, revision=args.model_revision, load_in_4bit=True, use_exact_model_name=True,
        max_seq_length=2048)
    model = FastLanguageModel.get_peft_model(
        model, r=8, lora_alpha=16, lora_dropout=0, bias="none", random_state=args.seed,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth")
    common = dict(seed=args.seed, data_seed=args.seed, per_device_train_batch_size=1,
                  gradient_accumulation_steps=4, num_train_epochs=1, report_to="none",
                  save_strategy="no", bf16=torch.cuda.is_bf16_supported(),
                  fp16=not torch.cuda.is_bf16_supported())
    sft = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=Dataset.from_list(supervised),
                     args=SFTConfig(output_dir=str(args.output / "sft"), learning_rate=1e-4,
                                    max_length=2048, completion_only_loss=True, **common))
    sft.train()
    adapter = args.output / "sft"
    model.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)
    del sft
    model.load_adapter(str(adapter), adapter_name="reference", is_trainable=False)
    model.set_adapter("default")
    dpo = DPOTrainer(model=model, processing_class=tokenizer, train_dataset=Dataset.from_list(preferences),
                     args=DPOConfig(output_dir=str(args.output / "dpo"), learning_rate=5e-6,
                                    model_adapter_name="default", ref_adapter_name="reference",
                                    beta=0.1, max_length=2048, **common))
    dpo.train()
    model.save_pretrained(args.output / "dpo", selected_adapters=["default"])
    tokenizer.save_pretrained(args.output / "dpo")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    cli.add_argument("--model-revision", required=True, help="Immutable Hub revision")
    cli.add_argument("--mathdial-count", type=int, default=0)
    cli.add_argument("--mathdial-revision", help="Immutable eth-nlped/mathdial revision")
    cli.add_argument("--seed", type=int, default=17)
    args = cli.parse_args()
    if args.mathdial_count < 0 or (args.mathdial_count and not args.mathdial_revision):
        cli.error("Use a nonnegative MathDial count and supply its revision when mixing.")
    train(args)
