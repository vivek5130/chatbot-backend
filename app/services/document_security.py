"""Lightweight document normalization and prompt-injection review signals.

Findings are advisory: source text remains intact for audit and policy review.
The normalized text is used only for chunking and model context.
"""

import re
import unicodedata
from collections.abc import Mapping
from typing import Any


_INVISIBLE_FORMATTING = {
    "\u200b",  # zero-width space
    "\u200c",  # zero-width non-joiner
    "\u200d",  # zero-width joiner
    "\u2060",  # word joiner
    "\ufeff",  # byte-order mark / zero-width no-break space
    "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",  # bidi controls
    "\u2066", "\u2067", "\u2068", "\u2069",  # bidi isolates
}


def normalize_document_text(text: str) -> tuple[str, int]:
    """Return searchable text and the count of removed invisible/control chars.

    Unicode compatibility normalization makes common compatibility forms
    consistent. Newlines and tabs are retained; the original source is never
    overwritten by this function.
    """
    normalized = unicodedata.normalize("NFKC", text)
    output: list[str] = []
    removed = 0
    for character in normalized:
        if character in _INVISIBLE_FORMATTING:
            removed += 1
            output.append(" ")
            continue
        if unicodedata.category(character) == "Cc" and character not in "\n\r\t":
            removed += 1
            output.append(" ")
            continue
        output.append(character)
    return "".join(output), removed


def document_security_config(settings: Any) -> dict[str, Any]:
    """Return the versioned security-processing configuration for index metadata."""
    return {
        "scan_enabled": settings.document_injection_scan_enabled,
        "regexes": settings.document_injection_regexes,
        "normalization": "nfkc-and-invisible-control-separator-v1",
    }


def inspect_document_text(
    text: str,
    regexes: Mapping[str, str],
    *,
    enabled: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Normalize text and return stable, line-numbered security warnings.

    Regexes run against normalized text so compatibility characters and
    invisible separators cannot trivially evade the simple pattern checks.
    Warnings contain rule IDs and line numbers, not document snippets.
    """
    normalized, removed_count = normalize_document_text(text)
    findings: list[dict[str, Any]] = []
    if not enabled:
        return normalized, findings

    if removed_count:
        findings.append({
            "code": "invisible_or_control_characters",
            "severity": "warning",
            "count": removed_count,
            "lines": [],
            "message": "Invisible formatting or control characters were removed from indexed text.",
        })

    for code, pattern in regexes.items():
        try:
            expression = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"Invalid document injection regex '{code}': {exc}") from exc
        lines = sorted({normalized.count("\n", 0, match.start()) + 1 for match in expression.finditer(normalized)})
        if lines:
            findings.append({
                "code": code,
                "severity": "review",
                "count": len(lines),
                "lines": lines,
                "message": "Instruction-like text detected. Review this source; matching text was preserved.",
            })
    return normalized, findings
