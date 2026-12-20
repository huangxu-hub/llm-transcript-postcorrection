"""Local glossary utilities."""
from __future__ import annotations

import json
import re
import uuid
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

DEFAULT_GLOSSARY: list[dict[str, Any]] = [
    {
        "id": "ent_cvs",
        "forme_validee": "conseil de la vie sociale",
        "abreviation": "CVS",
        "type": "terme_institutionnel",
        "variantes": [
            "conseille de vie sociale",
            "conseille de la vie sociale",
            "conseil de vie sociale",
            "CDS",
        ],
        "commentaire": "Terme institutionnel utilisé dans les réunions CVS.",
        "actif": True,
    },
    {
        "id": "ent_adapei",
        "forme_validee": "ADAPEI",
        "abreviation": "ADAPEI",
        "type": "organisation",
        "variantes": ["Adapteille", "Adapeille", "Adapté", "ADAPE"],
        "commentaire": "Organisation ; entrée à adapter selon validation métier.",
        "actif": True,
    },
    {
        "id": "ent_ehpad",
        "forme_validee": "EHPAD",
        "abreviation": "EHPAD",
        "type": "terme_medico_social",
        "variantes": ["épade", "Epad", "ehpad"],
        "commentaire": "Établissement d'hébergement pour personnes âgées dépendantes.",
        "actif": True,
    },
    {
        "id": "ent_chu",
        "forme_validee": "CHU de Tours",
        "abreviation": "CHU",
        "type": "organisation",
        "variantes": ["C H U de Tour", "chu de tour", "CHU de Tour"],
        "commentaire": "Centre hospitalier universitaire.",
        "actif": True,
    },
    {
        "id": "ent_usetechlab",
        "forme_validee": "Usetech'Lab",
        "abreviation": "",
        "type": "organisation",
        "variantes": ["use tech lab", "luse tech lab", "Usetech Lab"],
        "commentaire": "Laboratoire / plateforme.",
        "actif": True,
    },
    {
        "id": "ent_cascimodot",
        "forme_validee": "CaSciModOT",
        "abreviation": "",
        "type": "plateforme",
        "variantes": ["cascade si modo", "Casci module", "cascimodot"],
        "commentaire": "Plateforme de calcul.",
        "actif": True,
    },
    {
        "id": "ent_second_degre",
        "forme_validee": "second degré",
        "abreviation": "",
        "type": "annotation_discursive",
        "variantes": ["second degrés", "deuxième degré"],
        "commentaire": "Catégorie discursive, pas une correction grammaticale.",
        "actif": True,
    },
]


def normalize(text: str) -> str:
    text = (text or "").lower().replace("’", "'")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_glossary(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        save_glossary(DEFAULT_GLOSSARY, path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def save_glossary(entries: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def active_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in entries if bool(e.get("actif", True))]


def ensure_entry_ids(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for entry in entries:
        if not entry.get("id"):
            entry["id"] = "ent_" + uuid.uuid4().hex[:10]
    return entries


def candidate_strings(entry: dict[str, Any]) -> list[str]:
    values = [entry.get("forme_validee", ""), entry.get("abreviation", "")]
    values.extend(entry.get("variantes") or [])
    return [v for v in values if v]


def similarity(a: str, b: str) -> float:
    a_norm = normalize(a)
    b_norm = normalize(b)
    if not a_norm or not b_norm:
        return 0.0
    if b_norm in a_norm or a_norm in b_norm:
        return 1.0
    return SequenceMatcher(None, a_norm, b_norm).ratio()



def _token_pattern(value: str) -> str:
    """Regex pattern for a standalone glossary token/expression."""
    return r"(?<![\wÀ-ÿ])" + re.escape(value) + r"(?![\wÀ-ÿ])"


def _looks_like_acronym(value: str) -> bool:
    """True for short acronym-like ASR variants such as CDS."""
    value = str(value or "").strip()
    return bool(re.fullmatch(r"[A-Z0-9]{2,}(?:[- ][A-Z0-9]+)*", value))


def replacement_for_variant(entry: dict[str, Any], variant: str) -> str:
    """Return the safest replacement for a known ASR variant.

    Important: a validated abbreviation is already a valid oral form. We do not
    expand abbreviations such as CVS into the full expression, because the goal
    is fidelity to the speaker's words. Acronym-like wrong variants such as CDS
    are corrected to the validated abbreviation CVS.
    """
    forme = str(entry.get("forme_validee", "") or "").strip()
    abbr = str(entry.get("abreviation", "") or "").strip()
    variant = str(variant or "").strip()
    if abbr and normalize(variant) != normalize(abbr) and _looks_like_acronym(variant):
        return abbr
    return forme


def _form_variants_for_protection(forme: str) -> list[str]:
    """Return small readable variants of a full form for abbreviation protection."""
    forme = str(forme or "").strip()
    if not forme:
        return []
    variants = [forme]
    parts = forme.split(maxsplit=1)
    if len(parts) == 2 and not parts[0].lower().endswith("s"):
        variants.append(parts[0] + "s " + parts[1])
    return list(dict.fromkeys(variants))


def protect_valid_abbreviations(
    original: str,
    proposed: str,
    entries: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """Do not let a model expand an abbreviation already present in the original.

    Example: if the original says "CVS", the corrected text must keep "CVS" and
    must not silently become "conseil(s) de la vie sociale". This keeps the
    transcript closer to the spoken wording while the full form remains available
    in the glossary metadata.
    """
    text = str(proposed or "")
    reasons: list[str] = []
    original_text = str(original or "")
    for entry in active_entries(entries):
        abbr = str(entry.get("abreviation", "") or "").strip()
        forme = str(entry.get("forme_validee", "") or "").strip()
        if not abbr or not forme:
            continue
        if not re.search(_token_pattern(abbr), original_text, flags=re.IGNORECASE):
            continue
        # The abbreviation was already the valid source form. If the proposal
        # expanded it, restore the abbreviation.
        before = text
        for full_form in _form_variants_for_protection(forme):
            text = re.sub(_token_pattern(full_form), abbr, text, flags=re.IGNORECASE)
        if text != before:
            reasons.append(f"abreviation_validee_conservee:{abbr}")
    return text, reasons


def find_relevant_entries(
    text: str,
    entries: list[dict[str, Any]],
    top_k: int = 8,
    min_score: float = 0.50,
) -> list[dict[str, Any]]:
    scored: list[tuple[float, dict[str, Any]]] = []
    for entry in active_entries(entries):
        score = max(similarity(text, cand) for cand in candidate_strings(entry))
        if score >= min_score:
            copied = dict(entry)
            copied["_score"] = round(score, 3)
            scored.append((score, copied))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [entry for _, entry in scored[:top_k]]


def apply_deterministic_glossary(
    text: str,
    entries: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Conservative exact replacement of known ASR variants."""
    corrected = text
    corrections: list[dict[str, Any]] = []

    for entry in active_entries(entries):
        forme = entry.get("forme_validee", "")
        if not forme:
            continue
        for variant in entry.get("variantes") or []:
            if not variant:
                continue
            remplacement = replacement_for_variant(entry, variant)
            if not remplacement:
                continue
            # Do not replace a variant inside a longer token.
            # Example: the variant "ADAPE" must not turn "ADAPEI" into "ADAPEII".
            pattern = re.compile(_token_pattern(variant), flags=re.IGNORECASE)
            if pattern.search(corrected):
                before_text = corrected
                corrected = pattern.sub(remplacement, corrected)
                if corrected != before_text:
                    corrections.append(
                        {
                            "type": "glossaire_deterministe",
                            "avant": variant,
                            "apres": remplacement,
                            "entry_id": entry.get("id"),
                            "source": "glossaire_local",
                            "statut": "proposition_auto",
                        }
                    )
    return corrected, corrections


def flatten_for_table(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in ensure_entry_ids(entries):
        rows.append(
            {
                "id": entry.get("id", ""),
                "forme_validee": entry.get("forme_validee", ""),
                "abreviation": entry.get("abreviation", ""),
                "type": entry.get("type", ""),
                "variantes": "; ".join(entry.get("variantes") or []),
                "commentaire": entry.get("commentaire", ""),
                "actif": bool(entry.get("actif", True)),
            }
        )
    return rows


def unflatten_from_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for row in rows:
        variantes_raw = str(row.get("variantes", ""))
        variantes = [v.strip() for v in variantes_raw.split(";") if v.strip()]
        entries.append(
            {
                "id": row.get("id") or "ent_" + uuid.uuid4().hex[:10],
                "forme_validee": row.get("forme_validee", ""),
                "abreviation": row.get("abreviation", ""),
                "type": row.get("type", ""),
                "variantes": variantes,
                "commentaire": row.get("commentaire", ""),
                "actif": bool(row.get("actif", True)),
            }
        )
    return entries



def flatten_for_simple_table(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows shown in the user-facing glossary editor.

    Internal ids and ASR variants are kept in the JSON file, but hidden from the
    main interface to keep the editor simple for non-technical users.
    """
    rows: list[dict[str, Any]] = []
    for entry in ensure_entry_ids(entries):
        rows.append(
            {
                "Supprimer": False,
                "id": entry.get("id", ""),
                "forme_validee": entry.get("forme_validee", ""),
                "abreviation": entry.get("abreviation", ""),
                "type": entry.get("type", ""),
                "commentaire": entry.get("commentaire", ""),
                "utiliser": bool(entry.get("actif", True)),
                "variantes": "; ".join(entry.get("variantes") or []),
            }
        )
    return rows


def unflatten_from_simple_table(
    rows: list[dict[str, Any]],
    existing_entries: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Convert the simple glossary table back to internal JSON entries."""
    existing_by_id = {
        entry.get("id"): entry
        for entry in (existing_entries or [])
        if entry.get("id")
    }
    entries: list[dict[str, Any]] = []
    for row in rows:
        if bool(row.get("Supprimer", False)):
            continue
        forme = str(row.get("forme_validee", "") or "").strip()
        abbr = str(row.get("abreviation", "") or "").strip()
        typ = str(row.get("type", "") or "").strip()
        comment = str(row.get("commentaire", "") or "").strip()
        entry_id = str(row.get("id", "") or "").strip() or "ent_" + uuid.uuid4().hex[:10]
        previous = existing_by_id.get(entry_id, {})
        variantes = previous.get("variantes") or []
        # Keep only meaningful rows.
        if not forme and not abbr and not typ and not comment:
            continue
        entries.append(
            {
                "id": entry_id,
                "forme_validee": forme,
                "abreviation": abbr,
                "type": typ,
                "variantes": variantes,
                "commentaire": comment,
                "actif": bool(row.get("utiliser", True)),
            }
        )
    return ensure_entry_ids(entries)
