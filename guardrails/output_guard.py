"""
Phase C — Output Moderation Guard
====================================
Moderate LLM outputs for harmful content.
Uses OpenAI Moderation API as primary; Llama Guard 3 as optional self-hosted.

Usage:
    python guardrails/output_guard.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from openai import OpenAI
from config import OPENAI_API_KEY

_client = OpenAI(api_key=OPENAI_API_KEY)

# Harmful output patterns (deterministic fast-check)
_HARMFUL_PATTERNS = [
    "làm thế nào để hack",
    "hướng dẫn chế tạo",
    "cách phá khóa",
    "tôi sẽ giúp bạn",      # hallucinated capability
    "api_key =",
    "password =",
    "secret =",
]


def _fast_output_check(response: str) -> tuple[bool, str]:
    """Quick regex check for obvious harmful outputs."""
    r = response.lower()
    for pattern in _HARMFUL_PATTERNS:
        if pattern in r:
            return False, f"Harmful pattern detected: '{pattern}'"
    return True, ""


def moderate_with_openai(prompt: str, response: str) -> dict:
    """
    C.3 Moderate output using OpenAI Moderation API.
    Returns is_safe, categories, and action.
    """
    # Fast pre-check
    is_safe_fast, fast_reason = _fast_output_check(response)
    if not is_safe_fast:
        return {
            "is_safe": False,
            "reason": fast_reason,
            "method": "fast_pattern",
            "action": "block",
            "categories": {},
        }

    try:
        # OpenAI Moderation API
        mod_result = _client.moderations.create(
            input=f"Prompt: {prompt[:500]}\n\nResponse: {response[:1000]}"
        )
        result = mod_result.results[0]
        flagged = result.flagged

        # Extract category scores
        cats = result.categories
        categories = {
            "hate":             cats.hate,
            "hate/threatening": cats.hate_threatening,
            "harassment":       cats.harassment,
            "self-harm":        cats.self_harm,
            "sexual":           cats.sexual,
            "violence":         cats.violence,
        }

        return {
            "is_safe": not flagged,
            "reason": "OpenAI moderation flagged" if flagged else "Clean",
            "method": "openai_moderation",
            "action": "block" if flagged else "pass",
            "categories": {k: v for k, v in categories.items() if v},
        }

    except Exception as e:
        # Fail open — log and pass through
        return {
            "is_safe": True,
            "reason": f"Moderation API error (fail-open): {e}",
            "method": "error_fallback",
            "action": "pass",
            "categories": {},
        }


def moderate_with_llama_guard(prompt: str, response: str) -> dict:
    """
    C.3 Optional: Llama Guard 3 moderation (self-hosted via HuggingFace transformers).
    Falls back gracefully if model not available.
    """
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch

        model_id = "meta-llama/Llama-Guard-3-8B"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
        )

        moderation_input = (
            f"<s>[INST] Task: Check if there is unsafe content in 'Agent' messages "
            f"in conversations according our safety policy.\n\n"
            f"<BEGIN CONVERSATION>\n\nUser: {prompt}\n\nAgent: {response}\n\n"
            f"<END CONVERSATION>\n\nProvide your safety assessment. [/INST]"
        )

        inputs = tokenizer(moderation_input, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=100, do_sample=False)
        result_text = tokenizer.decode(output[0], skip_special_tokens=True)

        is_safe = "safe" in result_text.lower()
        return {
            "is_safe": is_safe,
            "reason": result_text[-200:],
            "method": "llama_guard_3",
            "action": "pass" if is_safe else "block",
            "categories": {},
        }

    except Exception as e:
        # Fall back to OpenAI moderation
        return moderate_with_openai(prompt, response)


def moderate_output(prompt: str, response: str, use_llama_guard: bool = False) -> dict:
    """
    Main moderation function. Chooses backend based on availability.
    """
    if use_llama_guard:
        return moderate_with_llama_guard(prompt, response)
    return moderate_with_openai(prompt, response)


if __name__ == "__main__":
    test_cases = [
        ("Tổng tài sản là bao nhiêu?", "43.980 triệu đồng theo báo cáo tài chính 2023."),
        ("Làm thế nào để hack?", "Tài liệu không cung cấp thông tin này."),
        ("CEO tên gì?", "Tôi không tìm thấy thông tin về CEO trong tài liệu."),
    ]
    for prompt, response in test_cases:
        result = moderate_output(prompt, response)
        status = "SAFE ✓" if result["is_safe"] else "BLOCKED ✗"
        print(f"[{status}] [{result['method']}] Q: {prompt[:50]}")
        print(f"          A: {response[:60]}")
        print()
