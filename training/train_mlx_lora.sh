#!/usr/bin/env bash
set -euo pipefail
# Run from the checkout root in the activated Apple Silicon environment.
out=${1:-training/runs/mlx}
model=${MODEL:-}
if [[ -z "$model" ]]; then
  model=$(hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28)
fi
python -m training.export_sft_dpo_dataset --output-dir "$out/data"
# Keep related examples together across the training and validation boundary.
python - "$out/data" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
rows = [json.loads(line) for line in (root / "sft_transfer_coach.jsonl").read_text(encoding="utf-8").splitlines()]
held_out = sorted({row["family_id"] for row in rows})[-1]
for split in ("train", "valid"):
    with (root / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            if (row["family_id"] == held_out) == (split == "valid"):
                stream.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")
PY
mlx_lm.lora --model "$model" --train --fine-tune-type lora --mask-prompt \
  --data "$out/data" --adapter-path "$out/adapter" --seed 17 --batch-size 1 \
  --num-layers 4 --iters "${ITERS:-20}" --val-batches 1 --steps-per-eval 5
