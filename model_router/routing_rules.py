import re
from typing import Dict

from config import MODEL_POOLS


LEGACY_TIER_MAP = {
    "cheap": "cheap",
    "mid": "balanced",
    "balanced": "balanced",
    "strong": "premium",
    "premium": "premium",
    "elite": "reasoning",
    "reasoning": "reasoning",
    "coding": "coding",
}


PROMPT_LINE_RE = re.compile(r"^Prompt:\s*(.*)$", re.MULTILINE | re.DOTALL)
TIER_LINE_RE = re.compile(r"^Tier:\s*([A-Za-z_-]+)\s*$", re.MULTILINE)


def normalize_tier(tier: str) -> str:
    normalized = LEGACY_TIER_MAP.get(tier.strip().lower())
    if normalized is None:
        raise ValueError(f"Unknown tier {tier!r}")
    return normalized


def extract_prompt_and_tier(user_content: str) -> Dict[str, str]:
    tier_match = TIER_LINE_RE.search(user_content)
    if not tier_match:
        raise ValueError("Could not find a 'Tier:' line")

    prompt_match = PROMPT_LINE_RE.search(user_content)
    if not prompt_match:
        raise ValueError("Could not find a 'Prompt:' section")

    prompt = prompt_match.group(1)
    stop = prompt.find("\nReturn exactly")
    if stop >= 0:
        prompt = prompt[:stop]

    return {
        "tier": normalize_tier(tier_match.group(1)),
        "prompt": prompt.strip(),
    }


def choose_target_model(prompt: str, tier: str) -> str:
    text = prompt.lower()
    pool = MODEL_POOLS[tier]

    if tier == "cheap":
        if any(word in text for word in ["extract", "classify", "label", "regex", "json", "csv"]):
            return "gpt-5-nano"
        if any(word in text for word in ["reformat", "format", "template", "strict"]):
            return "gpt-5.4-nano"
        if any(word in text for word in ["scan", "many", "bulk", "latency", "fast"]):
            return "gemini-3.1-flash-lite-preview"
        return "gpt-5-mini" if "write" in text or "summarize" in text else pool[0]

    if tier == "balanced":
        if any(word in text for word in ["transcript", "summarize", "action item", "meeting"]):
            return "gpt-5.4-mini"
        if any(word in text for word in ["scan", "long", "broad context", "many documents"]):
            return "gemini-2.5-flash"
        if any(word in text for word in ["quick", "latency", "real-time", "fast"]):
            return "gemini-3-flash-preview"
        if any(word in text for word in ["sensitive", "stakeholder", "tone", "policy"]):
            return "claude-sonnet-4-5@20250929"
        return "gpt-5-mini"

    if tier == "premium":
        if any(word in text for word in ["research", "report", "multi-document", "synthesis", "literature"]):
            return "gemini-2.5-pro"
        if any(word in text for word in ["strategy", "large-context", "document understanding"]):
            return "claude-opus-4-7"
        if any(word in text for word in ["nuance", "stakeholder", "planning", "ambiguous"]):
            return "claude-opus-4-6"
        if any(word in text for word in ["complex", "architecture", "deep reasoning"]):
            return "gpt-5.5"
        return "gpt-5.4" if "production" in text or "high-stakes" in text else "gpt-5"

    if tier == "reasoning":
        if any(word in text for word in ["research", "documents", "large-context", "long reasoning", "strategic"]):
            return "claude-opus-4-7"
        if any(word in text for word in ["multi-document", "knowledge", "synthesis", "report"]):
            return "gemini-2.5-pro"
        if any(word in text for word in ["architecture", "constraints", "proof", "competitive"]):
            return "gpt-5.5"
        return "gpt-5.4"

    if tier == "coding":
        if any(word in text for word in ["swe-bench", "patch", "agentic", "multi-file", "competitive programming"]):
            return "gpt-5.5"
        if any(word in text for word in ["code review", "repository analysis", "refactor", "debug"]):
            return "claude-sonnet-4-6"
        if any(word in text for word in ["architecture", "distributed", "deep reasoning"]):
            return "claude-opus-4-7"
        return "gpt-5.4"

    raise ValueError(f"Unknown tier {tier!r}")


def validate_record(record: Dict[str, str]) -> None:
    tier = record["tier"]
    model = record["target_model"]
    if tier not in MODEL_POOLS:
        raise ValueError(f"Unknown tier {tier!r}")
    if model not in MODEL_POOLS[tier]:
        raise ValueError(f"Model {model!r} is not allowed for tier {tier!r}")
