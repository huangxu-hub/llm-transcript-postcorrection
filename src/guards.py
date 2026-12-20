"""Garde-fous for correction outputs."""
from __future__ import annotations

import re
from typing import Any

MARKER_RE = re.compile(r"〔[^〕]+〕")


def extract_markers(text: str) -> list[str]:
    return MARKER_RE.findall(text or "")


def has_markdown_pollution(text: str) -> bool:
    forbidden = ("**", "```", "# ", "<b>", "</b>", "<i>", "</i>")
    return any(token in (text or "") for token in forbidden)


def validate_correction(
    original: str,
    proposed: str,
    modification_declared: Any | None = None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    proposed = proposed or ""

    if not proposed.strip():
        reasons.append("sortie_vide")

    if extract_markers(original) != extract_markers(proposed):
        reasons.append("marqueurs_oraux_modifies")

    if has_markdown_pollution(proposed):
        reasons.append("pollution_markdown")

    original_len = len(original.strip())
    proposed_len = len(proposed.strip())
    if original_len > 20:
        ratio = proposed_len / max(original_len, 1)
        if ratio < 0.45:
            reasons.append("troncature_probable")
        if ratio > 2.20:
            reasons.append("expansion_probable")

    if modification_declared is False and proposed != original:
        reasons.append("decision_incoherente_modification_false")

    if re.search(r"\b(désolé|je ne peux pas|voici|correction proposée)\b", proposed, flags=re.IGNORECASE):
        reasons.append("texte_explicatif_dans_sortie")

    return len(reasons) == 0, reasons


def guard_or_fallback(
    original: str,
    proposed: str,
    modification_declared: Any | None = None,
) -> tuple[str, list[str], bool]:
    ok, reasons = validate_correction(original, proposed, modification_declared)
    if ok:
        return proposed, reasons, False
    return original, reasons, True
