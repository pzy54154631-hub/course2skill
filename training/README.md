# Training a bilingual transfer coach

Run the exporter from the checkout root in an environment with Course2Skill installed. It reads assumption deltas and external prerequisites from `community/transfer_graph/appm_ds_skills.json` and uses independently written workplace discussions. It produces UTF-8 JSONL with LF line endings in stable graph order. Export requires no network, credentials, Torch or accelerator.

```sh
python -m training.export_sft_dpo_dataset --output-dir training/runs/seed
```

| File | Training signal |
| --- | --- |
| `sft_transfer_coach.jsonl` | Bilingual cued discussions of each assumption change and handover questions about external prerequisites. |
| `dpo_socratic_vs_spoiler.jsonl` | Chosen and rejected responses about investigating changed assumptions, eliciting a colleague's reasoning, and handling hiring questions. |

Every row carries `synthetic_curriculum_seed`. Family IDs support grouping examples for validation. The exporter has no input for student work or handoffs. The optional MathDial mix below is a separate public research source.

## Choosing the engineering approach

| Approach | When it fits | Main cost or limitation |
| --- | --- | --- |
| API coach with Course2Skill tools | Start here to change scenarios, fetch the current rubric, or audit how the coach reached feedback. Select DeepSeek, Qwen or OpenAI according to service availability, data routing and tool-call support for your account. Offline mode supports public practice without a provider. | Live turns incur provider latency and token charges. Test tool calls with the selected model and endpoint. |
| SFT LoRA | Adapt recurring question style or bilingual explanations for a locally served Qwen model. An adapter is small relative to the base model and can be changed independently. | Requires suitable hardware and evaluation. A small public seed can teach phrasing or memorize the exercise. |
| DPO after SFT | Prefer questions that elicit assumptions and teach the model to withhold hints during a diagnostic. | Requires comparisons between chosen and rejected continuations and a reference policy. Preference quality determines what the adapter learns. |

Keep access checks, scoring, exposure tracking, Near/Far separation and the strict public handoff in the application for either model. An adapter trained on these seeds has seen the six families' general methods. Evaluate it on independently authored, held-out families and check spoiler rates and unsupported claims before deployment. The six-pair simulator evaluates the transfer model, not coach quality.

## Apple Silicon · MLX SFT

Install `mlx-lm` and the Hugging Face `hf` CLI in an Apple Silicon Python environment. Run the following from the checkout root.

```sh
bash training/train_mlx_lora.sh training/runs/mlx
```

The recipe downloads a pinned Qwen/Qwen2.5-7B-Instruct snapshot, masks prompt tokens, holds out one whole family, and saves the adapter under the specified directory. Set `MODEL` to a pinned local snapshot or compatible quantized MLX conversion of that base for repeat runs. A quantized base reduces unified-memory demand. Batch size, sequence length and trainable layers also affect memory. The short default run exercises the pipeline. Validation loss on one small family is exploratory. [MLX-LM LoRA guide](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)

## NVIDIA CUDA · Unsloth SFT and TRL DPO

Use a separate CUDA environment with a visible NVIDIA GPU. Install a compatible CUDA PyTorch build and Unsloth following its installation guide. The template targets the TRL 0.24.0 API for conversational prompt/completion SFT and named DPO reference adapters. Check the resolved environment with `pip check`. [Unsloth](https://github.com/unslothai/unsloth) · [TRL DPO trainer](https://huggingface.co/docs/trl/v0.24.0/en/dpo_trainer)

```sh
QWEN_COMMIT=a09a35458c702b33eeacc393d103063234e8bc28
python -m pip install 'unsloth==2025.11.4' 'trl==0.24.0'
python -m pip check
python -m training.export_sft_dpo_dataset --output-dir training/runs/seed
python -m training.train_unsloth_dpo --data training/runs/seed --output training/runs/cuda \
  --model-revision "$QWEN_COMMIT" --seed 17
```

To include public MathDial prompts during SFT, append `--mathdial-count 8 --mathdial-revision "$MATHDIAL_COMMIT"` with an immutable dataset revision. The loader takes seeded train-split dialogues in their published order within each conversation, selects a teacher question and supplies the preceding context. Only exported preference pairs go into DPO. Attribute Macina et al., MathDial (2023), CC BY 4.0, and document this extraction when sharing adaptations. [Dataset and license](https://huggingface.co/datasets/eth-nlped/mathdial)

SFT trains a low-rank adapter on a four-bit base. DPO starts with that adapter and evaluates preferences against a separate frozen copy of the SFT adapter. Save the base and dataset revisions, checkout revision and `pip freeze` output with each run. A fixed seed reproduces example selection. GPU kernels, dependency versions and hardware can still affect weights.

Apple Silicon uses local unified memory and incurs no hourly cloud rental. CUDA rental is useful for repeated DPO runs or larger batches. Compare measured training tokens per second, peak memory and elapsed time on a short run with the same sequence lengths. Estimate rental cost from elapsed hours times the quoted rate, plus storage. No training throughput, model-quality improvement or hiring outcome has been measured here.
