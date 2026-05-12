"""
Phase C — Guardrails: PII Detection & Redaction
=================================================
Uses Microsoft Presidio for entity detection + anonymization.
Falls back to regex-based detection if Presidio not installed.

Usage:
    python guardrails/pii_guard.py
"""

import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ── Regex fallback patterns (for environments without Presidio) ────────────────
_REGEX_PATTERNS = {
    "EMAIL_ADDRESS": re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
    "PHONE_NUMBER":  re.compile(r"(\+84|0)\d{9,10}"),
    "VN_CCCD":       re.compile(r"\b\d{12}\b"),           # 12-digit national ID
    "VN_CMND":       re.compile(r"\b\d{9}\b"),            # 9-digit old ID
    "CREDIT_CARD":   re.compile(r"\b(?:\d[ -]?){13,16}\b"),
}

_REDACT_MAP = {
    "EMAIL_ADDRESS": "[EMAIL REDACTED]",
    "PHONE_NUMBER":  "[PHONE REDACTED]",
    "VN_CCCD":       "[CCCD REDACTED]",
    "VN_CMND":       "[CMND REDACTED]",
    "CREDIT_CARD":   "[CARD REDACTED]",
    "PERSON":        "[NAME REDACTED]",
}


def _regex_detect(text: str) -> tuple[str, list[str]]:
    """Fallback regex PII detection and redaction."""
    entities_found = []
    redacted = text
    for entity, pattern in _REGEX_PATTERNS.items():
        if pattern.search(redacted):
            entities_found.append(entity)
            redacted = pattern.sub(_REDACT_MAP[entity], redacted)
    return redacted, entities_found


def detect_and_redact_pii(text: str) -> dict:
    """
    C.1 Detect and redact PII.
    Uses Presidio if available; falls back to regex.
    Covers: EMAIL_ADDRESS, PHONE_NUMBER, PERSON, VN_CCCD (12-digit).
    """
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine

        analyzer   = AnalyzerEngine()
        anonymizer = AnonymizerEngine()

        results = analyzer.analyze(
            text=text,
            entities=["EMAIL_ADDRESS", "PHONE_NUMBER", "PERSON", "CREDIT_CARD"],
            language="en",
        )

        # Also detect Vietnamese CCCD (12 digits) via regex
        vn_cccd = re.compile(r"\b\d{12}\b")
        anonymized_text = anonymizer.anonymize(text=text, analyzer_results=results).text
        if vn_cccd.search(anonymized_text):
            anonymized_text = vn_cccd.sub("[CCCD REDACTED]", anonymized_text)
            entity_types = [r.entity_type for r in results] + ["VN_CCCD"]
        else:
            entity_types = [r.entity_type for r in results]

        method = "presidio"
        redacted = anonymized_text

    except ImportError:
        # Presidio not installed — use regex fallback
        redacted, entity_types = _regex_detect(text)
        method = "regex_fallback"

    has_pii = len(entity_types) > 0
    return {
        "original": text,
        "anonymized": redacted,
        "entities_found": list(set(entity_types)),
        "has_pii": has_pii,
        "method": method,
        "action": "redact" if has_pii else "pass",
    }


if __name__ == "__main__":
    test_cases = [
        "Liên hệ John Doe tại john.doe@example.com hoặc 0912345678.",
        "CCCD: 012345678901 — hồ sơ nhân viên.",
        "Câu hỏi về nghị định 13/2023.",
        "Thẻ tín dụng: 4111 1111 1111 1111 hết hạn 12/25.",
    ]
    for t in test_cases:
        result = detect_and_redact_pii(t)
        print(f"Original:  {result['original']}")
        print(f"Redacted:  {result['anonymized']}")
        print(f"Entities:  {result['entities_found']}  |  Action: {result['action']}")
        print()
