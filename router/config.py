from pathlib import Path


BASE_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
LABELS = ["cheap", "mid", "strong", "premium", "elite"]

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
TRAIN_FILE = DATA_DIR / "train.jsonl"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "router-lora"

MAX_LENGTH = 512
EPOCHS = 3
LEARNING_RATE = 2e-4
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

SEED = 42
