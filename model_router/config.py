from pathlib import Path


BASE_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
ADAPTER_NAME = "model_router"

AVAILABLE_MODELS = [
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-5",
    "gpt-5.1",
    "gpt-5.2",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "gpt-5.5",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite-preview",
    "claude-sonnet-4-5@20250929",
    "claude-sonnet-4-6",
    "claude-opus-4-6",
    "claude-opus-4-7",
]

MODEL_POOLS = {
    "cheap": [
        "gpt-5-nano",
        "gpt-5-mini",
        "gpt-5.4-nano",
        "gemini-3.1-flash-lite-preview",
    ],
    "balanced": [
        "gpt-5-mini",
        "gpt-5.4-mini",
        "gemini-2.5-flash",
        "gemini-3-flash-preview",
        "claude-sonnet-4-5@20250929",
    ],
    "premium": [
        "gpt-5",
        "gpt-5.4",
        "gpt-5.5",
        "gemini-2.5-pro",
        "claude-opus-4-6",
        "claude-opus-4-7",
    ],
    "reasoning": [
        "gpt-5.5",
        "gpt-5.4",
        "gemini-2.5-pro",
        "claude-opus-4-7",
    ],
    "coding": [
        "gpt-5.5",
        "gpt-5.4",
        "claude-sonnet-4-6",
        "claude-opus-4-7",
    ],
}

TIERS = list(MODEL_POOLS)
MODEL_LABELS = AVAILABLE_MODELS

PROJECT_DIR = Path(__file__).resolve().parent
REPO_DIR = PROJECT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
SOURCE_TRAIN_FILE = REPO_DIR / "model_data" / "train.jsonl"
SOURCE_VALID_FILE = REPO_DIR / "model_data" / "valid.jsonl"
TRAIN_FILE = DATA_DIR / "train.jsonl"
VALID_FILE = DATA_DIR / "valid.jsonl"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "model-router-lora"

MAX_LENGTH = 768
EPOCHS = 3
LEARNING_RATE = 2e-4
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

SEED = 42
