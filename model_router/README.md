# Model Router Adapter

Adapter 2 routes:

```text
(Prompt + Tier) -> Best Model
```

It is independent from the tier router in `router/` and saves its LoRA adapter to:

```text
model_router/outputs/model-router-lora/model_router
```

## Data

Build training and validation JSONL files from `model_data/*.jsonl` plus synthetic
model-routing examples:

```bash
cd model_router
python build_dataset.py
python validate_data.py
```

Each row uses instruction tuning format:

```json
{"messages":[{"role":"user","content":"Tier: coding\n\nPrompt: Build a patch for this SWE-Bench issue."},{"role":"assistant","content":"gpt-5.5"}]}
```

The assistant target is always only the model name.

## Training

Use Python 3.10 or newer. Python 3.12 is recommended on macOS because older
Python versions cannot install the required `bitsandbytes` build.

```bash
cd model_router
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python train.py
```

If you already have the existing Adapter 1 virtualenv, you can reuse it instead
of creating a second environment:

```bash
cd model_router
../router/.venv/bin/python train.py
```

The base model is `HuggingFaceTB/SmolLM2-1.7B-Instruct`. Training uses QLoRA
with the same defaults as Adapter 1.

For a smoke test:

```bash
python train.py --max-steps 1 --output-dir outputs/model-router-smoke
```

## Inference

```bash
cd model_router
python predict.py
```

The predictor receives a tier and prompt, scores only the candidate models for
that tier, and returns the best model plus confidence.

To test a non-default adapter directory:

```bash
python predict.py --adapter-dir outputs/model-router-smoke
```

## Evaluation

```bash
cd model_router
python evaluate.py
```

For a quick smoke test after training:

```bash
python evaluate.py --limit 50
```

For the smoke adapter:

```bash
python evaluate.py --adapter-dir outputs/model-router-smoke --limit 20
```

## End-to-End Routing

From the repo root, route a prompt through both adapters:

```bash
router/.venv/bin/python route.py --prompt "Build a patch for this SWE-Bench issue and explain the root cause."
```

Or load both adapters once and keep entering prompts:

```bash
router/.venv/bin/python route.py
```

Type `exit`, `quit`, `q`, or press Enter on a blank prompt to stop.

If you want to test with the one-step smoke adapter:

```bash
router/.venv/bin/python route.py \
  --model-router-dir model_router/outputs/model-router-smoke \
  --prompt "Build a patch for this SWE-Bench issue and explain the root cause."
```

The result shape is:

```json
{
  "prompt": "...",
  "tier": "reasoning",
  "model": "gpt-5.5",
  "tier_confidence": 0.92,
  "model_confidence": 0.81,
  "latency_seconds": 1.234
}
```
