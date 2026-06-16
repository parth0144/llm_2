# SmolLM2 Router QLoRA Fine-Tuning

This project fine-tunes `HuggingFaceTB/SmolLM2-1.7B-Instruct` with QLoRA to classify prompts into:

```text
cheap, mid, strong, premium, elite
```

The JSONL dataset is loaded from `data/train.jsonl` and converted from chat messages into prompt-classification examples.

## Environment Setup

Use Python 3.10 or newer. A CUDA GPU is recommended for local QLoRA training.
On Apple Silicon/MPS, the training script uses PyTorch AdamW because the
bitsandbytes 8-bit optimizer kernels are not implemented for MPS.

```bash
cd router
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

If `bitsandbytes` installation fails, install the build that matches your CUDA and PyTorch versions.

## Training

```bash
python train.py
```

The LoRA adapter and tokenizer files are saved to:

```text
outputs/router-lora
```

Training uses:

```text
epochs: 3
learning_rate: 2e-4
batch_size: 4
gradient_accumulation_steps: 4
max_length: 512
LoRA r: 16
LoRA alpha: 32
LoRA dropout: 0.05
```

Optimizer selection is automatic:

```text
CUDA: paged_adamw_8bit
MPS/CPU: adamw_torch
```

## Inference

After training:

```bash
python predict.py
```

The model is loaded once, then the script accepts prompts in a loop. Press Enter
on a blank prompt to exit.

Example:

```text
Enter prompt:
My regex is not matching optional groups.
```

Example output:

```json
{
  "tier": "elite",
  "confidence": 0.93
}
```

The prediction path computes confidence by scoring all five candidate labels in
one batched model pass.
