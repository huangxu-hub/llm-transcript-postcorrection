"""Local correction memory."""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .glossary import normalize


def load_memory(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(value)
    return records


def save_memory(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for record in records:
        record.setdefault("id", "mem_" + uuid.uuid4().hex[:12])
        record.setdefault("actif", True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""), encoding="utf-8")


def append_memory(path: str | Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(record)
    rec.setdefault("id", "mem_" + uuid.uuid4().hex[:12])
    rec.setdefault("date", datetime.now().isoformat(timespec="seconds"))
    rec.setdefault("source", "validation_humaine")
    rec.setdefault("actif", True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(rec, ensure_ascii=False) + "\n")


def memory_similarity(text: str, record: dict[str, Any]) -> float:
    text_norm = normalize(text)
    fields = [
        record.get("avant", ""),
        record.get("apres", ""),
        record.get("texte_original", ""),
        record.get("texte_final_humain", ""),
    ]
    scores: list[float] = []
    for field in fields:
        field_norm = normalize(field)
        if not field_norm:
            continue
        if field_norm in text_norm or text_norm in field_norm:
            scores.append(1.0)
        else:
            scores.append(SequenceMatcher(None, text_norm, field_norm).ratio())
    return max(scores) if scores else 0.0


def find_relevant_memory(
    text: str,
    records: list[dict[str, Any]],
    top_k: int = 5,
    min_score: float = 0.45,
) -> list[dict[str, Any]]:
    scored: list[tuple[float, dict[str, Any]]] = []
    for record in records:
        if record.get("actif") is False:
            continue
        score = memory_similarity(text, record)
        if score >= min_score:
            copied = dict(record)
            copied["_score"] = round(score, 3)
            scored.append((score, copied))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [record for _, record in scored[:top_k]]


def decision_to_memory_record(
    segment: dict[str, Any],
    decision: str,
    commentaire: str = "",
) -> dict[str, Any]:
    original = segment.get("texte_original", "")
    proposed = segment.get("texte_corrige_auto", original)
    final = segment.get("texte_final", proposed)

    if decision == "conserver":
        kind = "non_correction"
        after = original
    elif decision == "modifier":
        kind = "correction_modifiee"
        after = final
    elif decision == "accepter":
        kind = "correction_acceptee"
        after = proposed
    else:
        kind = "a_verifier"
        after = final

    return {
        "type": kind,
        "segment_id": segment.get("id"),
        "avant": original,
        "proposition_modele": proposed,
        "apres": after,
        "decision_humaine": decision,
        "raison": commentaire,
    }


def reusable_memory_record(segment: dict[str, Any], decision: str) -> bool:
    """Return True only when a human decision is likely reusable.

    The validation journal records every decision. The memory should remain
    compact: it stores only corrections/non-corrections that can guide future
    cases.
    """
    original = str(segment.get("texte_original", "") or "")
    proposed = str(segment.get("texte_corrige_auto", original) or "")
    final = str(segment.get("texte_final", proposed) or "")
    if decision == "a_verifier":
        return False
    if decision == "modifier":
        return normalize(original) != normalize(final)
    if decision == "conserver":
        return normalize(original) != normalize(proposed)
    if decision == "accepter":
        if normalize(original) == normalize(proposed):
            return False
        for correction in segment.get("corrections", []) or []:
            ctype = str(correction.get("type", "")).lower()
            source = str(correction.get("source", "")).lower()
            if any(token in ctype for token in ("glossaire", "entite", "terme")) or "glossaire" in source:
                return True
        return False
    return False


def append_memory_dedup(path: str | Path, record: dict[str, Any]) -> bool:
    """Append or update a reusable memory record.

    Returns True when the memory file changed.
    """
    path = Path(path)
    records = load_memory(path)
    rec = dict(record)
    key = "|".join([
        normalize(str(rec.get("type", ""))),
        normalize(str(rec.get("avant", ""))),
        normalize(str(rec.get("apres", ""))),
        normalize(str(rec.get("decision_humaine", ""))),
    ])
    for existing in records:
        existing_key = "|".join([
            normalize(str(existing.get("type", ""))),
            normalize(str(existing.get("avant", ""))),
            normalize(str(existing.get("apres", ""))),
            normalize(str(existing.get("decision_humaine", ""))),
        ])
        if existing_key == key:
            existing["occurrences"] = int(existing.get("occurrences", 1) or 1) + 1
            existing["date_derniere_occurrence"] = datetime.now().isoformat(timespec="seconds")
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
            return True
    rec.setdefault("occurrences", 1)
    rec.setdefault("actif", True)
    append_memory(path, rec)
    return True
