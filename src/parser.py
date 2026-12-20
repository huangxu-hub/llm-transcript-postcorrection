"""Parsers for raw and enriched Markdown transcript formats."""
from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, asdict
from typing import Any

HEADER_RE = re.compile(
    r"^###\s+"
    r"(?P<start>\d\d:\d\d:\d\d\.\d+)\s+-->\s+"
    r"(?P<end>\d\d:\d\d:\d\d\.\d+)\s+\|\s+"
    r"(?P<locuteur>.+?)\s*$",
    flags=re.MULTILINE,
)
THEME_HEADING_RE = re.compile(r"^###\s+Thème\s*:\s*(?P<theme>.+?)\s*$", flags=re.MULTILINE | re.IGNORECASE)
DOCUMENT_META_RE = re.compile(r"<!--\s*POSTCORRECTION_DOCUMENT\s+(?P<data>[A-Za-z0-9_\-=]+)\s*-->")
SEGMENT_META_RE = re.compile(r"<!--\s*POSTCORRECTION_SEGMENT\s+(?P<data>[A-Za-z0-9_\-=]+)\s*-->")

GENERATED_ANNOTATION_PREFIXES = (
    "> acte :",
    "> **",
    "> ⚠",
    "> correction proposée :",
    "> Version générée automatiquement",
    "> répond à :",
    "> rupture thématique",
    "> nouveau thème",
    "## Thème :",
    "### Thème :",
)


def encode_hidden_metadata(value: dict[str, Any]) -> str:
    """Encode JSON metadata for an invisible Markdown HTML comment."""
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_hidden_metadata(value: str) -> dict[str, Any]:
    try:
        raw = base64.urlsafe_b64decode(value.encode("ascii"))
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def clean_generated_annotation_lines(content: str) -> str:
    """Remove readable-export metadata when only spoken text is needed."""
    lines = []
    for line in str(content or "").splitlines():
        stripped = line.strip()
        if SEGMENT_META_RE.fullmatch(stripped) or DOCUMENT_META_RE.fullmatch(stripped):
            continue
        if any(stripped.startswith(prefix) for prefix in GENERATED_ANNOTATION_PREFIXES):
            continue
        if stripped == "---":
            continue
        lines.append(line)
    return "\n".join(lines).strip()


@dataclass
class Segment:
    id: str
    start: str
    end: str
    locuteur: str
    texte: str
    index: int
    is_info: bool = False
    is_warning_segment: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_warning_text(text: str) -> bool:
    normalized = (text or "").lower()
    return (
        "segment probablement halluciné" in normalized
        or "non fiable" in normalized
        or "silence ou bruit possible" in normalized
    )


def parse_markdown_transcript(markdown_text: str) -> tuple[str, list[Segment]]:
    """Parse a raw Markdown transcript and return preamble + ordered segments."""
    matches = list(HEADER_RE.finditer(markdown_text))
    if not matches:
        raise ValueError(
            "Aucun segment trouvé. Le format attendu est : ### 00:00:00.00 --> 00:00:01.00 | L1"
        )

    preamble = markdown_text[: matches[0].start()].strip()
    segments: list[Segment] = []

    for i, match in enumerate(matches):
        content_start = match.end()
        content_end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown_text)
        content = clean_generated_annotation_lines(markdown_text[content_start:content_end].strip())
        locuteur = match.group("locuteur").strip()
        segments.append(
            Segment(
                id=f"seg_{i + 1:04d}",
                start=match.group("start"),
                end=match.group("end"),
                locuteur=locuteur,
                texte=content,
                index=i,
                is_info=locuteur.upper() == "INFO",
                is_warning_segment=is_warning_text(content),
            )
        )
    return preamble, segments


def is_enriched_markdown(markdown_text: str) -> bool:
    """Return True when Markdown looks like an editor/readable export."""
    lower = str(markdown_text or "").lower()
    return (
        "postcorrection_document" in lower
        or "postcorrection_segment" in lower
        or "# transcription corrigée et enrichie" in lower
        or bool(re.search(r"^>\s*acte\s*:", markdown_text, flags=re.MULTILINE | re.IGNORECASE))
        or bool(THEME_HEADING_RE.search(markdown_text))
    )


def _parse_aliases(markdown_text: str) -> dict[str, str]:
    aliases: dict[str, str] = {}
    section = re.search(
        r"^##\s+Locuteurs\s*$\s*(?P<body>.*?)(?=^##\s+|\Z)",
        markdown_text,
        flags=re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    if not section:
        return aliases
    for line in section.group("body").splitlines():
        match = re.match(r"^\s*-\s*(?P<code>[^:]+?)\s*:\s*(?P<alias>.+?)\s*$", line)
        if match:
            aliases[match.group("code").strip()] = match.group("alias").strip()
    return aliases


def _parse_summary(markdown_text: str, source_name: str) -> dict[str, Any]:
    metadata: dict[str, Any] = {"source_name": source_name, "import_format": "markdown_enrichi"}
    patterns = {
        "source_name": r"^-\s*fichier source\s*:\s*(.+?)\s*$",
        "model_correction": r"^-\s*modèle de correction\s*:\s*(.+?)\s*$",
        "model_enrichissement": r"^-\s*modèle d'enrichissement\s*:\s*(.+?)\s*$",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, markdown_text, flags=re.MULTILINE | re.IGNORECASE)
        if match and match.group(1).strip():
            metadata[key] = match.group(1).strip()
    return metadata


def _annotation_parts(body: str) -> list[str]:
    parts: list[str] = []
    for line in str(body or "").splitlines():
        stripped = line.strip()
        if not stripped.startswith(">"):
            continue
        stripped = stripped.lstrip("> ").replace("**", "").strip()
        if not stripped or stripped.lower().startswith("version générée automatiquement"):
            continue
        parts.extend(part.strip() for part in stripped.split("|") if part.strip())
    return parts


def _parse_visible_annotations(body: str, inherited_theme: str) -> tuple[dict[str, Any], str | None, list[str]]:
    enrich: dict[str, Any] = {
        "acte_dialogue": "incertain",
        "repond_a": None,
        "theme": inherited_theme or "",
        "theme_section": inherited_theme or "",
        "rupture_thematique_avant": False,
        "second_degre": {"label": "non_detecte", "indices": []},
    }
    repond_label: str | None = None
    warnings: list[str] = []
    for part in _annotation_parts(body):
        plain = part.strip().lstrip("⚠ ").strip()
        lower = plain.lower()
        if lower.startswith("acte :"):
            enrich["acte_dialogue"] = plain.split(":", 1)[1].strip().lower().replace("é", "e")
        elif lower.startswith("répond à :") or lower.startswith("repond à :") or lower.startswith("repond a :"):
            repond_label = plain.split(":", 1)[1].strip()
        elif lower.startswith("thème :") or lower.startswith("theme :"):
            theme = plain.split(":", 1)[1].strip()
            enrich["theme"] = theme
            enrich["theme_section"] = theme
        elif "rupture thématique avant ce passage" in lower or "rupture thematique avant ce passage" in lower:
            enrich["rupture_thematique_avant"] = True
        elif lower.startswith("second degré :") or lower.startswith("second degre :"):
            value = plain.split(":", 1)[1].strip()
            label, _, details = value.partition(";")
            indices: list[str] = []
            if "indices" in details.lower() and ":" in details:
                indices = [item.strip() for item in details.split(":", 1)[1].split(",") if item.strip()]
            enrich["second_degre"] = {"label": label.strip().lower().replace("é", "e"), "indices": indices}
        elif lower.startswith("à contrôler :") or lower.startswith("a contrôler :") or lower.startswith("a controler :"):
            warnings.extend(item.strip() for item in plain.split(":", 1)[1].split(",") if item.strip())
        elif "chevauchement possible" in lower:
            enrich["alerte_diarisation"] = {
                "type_alerte": "chevauchement_possible",
                "a_verifier_audio": True,
                "decoupage_recommande": False,
            }
        elif "segment non fiable" in lower:
            enrich["alerte_diarisation"] = {
                "type_alerte": "segment_non_fiable",
                "a_verifier_audio": True,
                "decoupage_recommande": False,
            }
        elif "passage à vérifier avec l'audio" in lower or "passage a verifier avec l'audio" in lower:
            enrich["alerte_diarisation"] = {
                "type_alerte": "verification_audio",
                "a_verifier_audio": True,
                "decoupage_recommande": False,
            }
    return enrich, repond_label, warnings


def _resolve_repond_labels(segments: list[dict[str, Any]], labels: dict[str, str]) -> None:
    by_short_start: dict[str, list[dict[str, Any]]] = {}
    for segment in segments:
        start = str(segment.get("start") or "")
        by_short_start.setdefault(start.split(".")[0], []).append(segment)
    for segment in segments:
        sid = str(segment.get("id") or "")
        label = labels.get(sid)
        if not label:
            continue
        # Current readable label contains a short timestamp, e.g. 00:00:19.
        match = re.search(r"\b(\d\d:\d\d:\d\d)(?:\.\d+)?\b", label)
        target_id = None
        if match:
            candidates = by_short_start.get(match.group(1), [])
            if len(candidates) == 1:
                target_id = candidates[0].get("id")
            elif candidates:
                # Speaker/alias at the beginning of the label helps disambiguate.
                speaker_hint = label.split(",", 1)[0].strip().lower()
                for candidate in candidates:
                    if str(candidate.get("locuteur_affiche") or candidate.get("locuteur") or "").lower() == speaker_hint:
                        target_id = candidate.get("id")
                        break
                target_id = target_id or candidates[0].get("id")
        if target_id:
            segment.setdefault("enrichissement", {})["repond_a"] = target_id


def import_enriched_markdown(markdown_text: str, source_name: str = "") -> dict[str, Any]:
    """Import a readable Markdown export without losing its annotations.

    Current exports are restored from their visible headings and annotation lines.
    Legacy Markdown files containing hidden round-trip metadata remain supported.
    """
    matches = list(HEADER_RE.finditer(markdown_text))
    if not matches:
        raise ValueError("Aucun passage horodaté trouvé dans le fichier Markdown.")

    hidden_document: dict[str, Any] = {}
    doc_match = DOCUMENT_META_RE.search(markdown_text)
    if doc_match:
        hidden_document = decode_hidden_metadata(doc_match.group("data"))

    aliases = dict(hidden_document.get("locuteur_aliases") or _parse_aliases(markdown_text))
    alias_to_code = {str(alias): str(code) for code, alias in aliases.items() if str(alias).strip()}
    metadata = dict(hidden_document.get("metadata") or _parse_summary(markdown_text, source_name))
    metadata.setdefault("source_name", source_name)
    metadata["import_format"] = "markdown_enrichi"

    themes = [(m.start(), m.group("theme").strip()) for m in THEME_HEADING_RE.finditer(markdown_text)]
    segments: list[dict[str, Any]] = []
    unresolved_labels: dict[str, str] = {}

    for i, match in enumerate(matches):
        content_start = match.end()
        content_end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown_text)
        body = markdown_text[content_start:content_end]
        inherited_theme = ""
        for pos, theme in themes:
            if pos < match.start():
                inherited_theme = theme
            else:
                break

        hidden_segment: dict[str, Any] = {}
        hidden_match = SEGMENT_META_RE.search(body)
        if hidden_match:
            hidden_segment = decode_hidden_metadata(hidden_match.group("data"))

        visible_locuteur = match.group("locuteur").strip()
        locuteur = str(hidden_segment.get("locuteur") or alias_to_code.get(visible_locuteur) or visible_locuteur)
        enrich_visible, repond_label, warnings_visible = _parse_visible_annotations(body, inherited_theme)
        enrich = hidden_segment.get("enrichissement") if isinstance(hidden_segment.get("enrichissement"), dict) else enrich_visible
        if not enrich.get("theme") and inherited_theme:
            enrich["theme"] = inherited_theme
        if not enrich.get("theme_section") and inherited_theme:
            enrich["theme_section"] = inherited_theme
        enrich.setdefault("acte_dialogue", "incertain")
        enrich.setdefault("repond_a", None)
        enrich.setdefault("rupture_thematique_avant", False)
        second = enrich.get("second_degre")
        if not isinstance(second, dict):
            second = {"label": str(second or "non_detecte"), "indices": []}
        second.setdefault("label", "non_detecte")
        second.setdefault("indices", [])
        enrich["second_degre"] = second

        text = clean_generated_annotation_lines(body)
        sid = str(hidden_segment.get("id") or f"seg_{i + 1:04d}")
        segment: dict[str, Any] = {
            **hidden_segment,
            "id": sid,
            "start": match.group("start"),
            "end": match.group("end"),
            "locuteur": locuteur,
            "locuteur_original": hidden_segment.get("locuteur_original", locuteur),
            "locuteur_affiche": visible_locuteur,
            "texte_original": hidden_segment.get("texte_original", text),
            "texte_corrige_auto": hidden_segment.get("texte_corrige_auto", text),
            "texte_version_actuelle": hidden_segment.get(
                "texte_version_actuelle",
                hidden_segment.get("texte_final", text),
            ),
            "utiliser_version_actuelle": bool(
                hidden_segment.get(
                    "utiliser_version_actuelle",
                    hidden_segment.get("decision_humaine", "non_revu") != "conserver",
                )
            ),
            "texte_final": text,
            "texte": text,
            "index": i,
            "is_info": bool(hidden_segment.get("is_info", visible_locuteur.upper() == "INFO")),
            "is_warning_segment": bool(hidden_segment.get("is_warning_segment", is_warning_text(text))),
            "corrections": hidden_segment.get("corrections", []),
            "llm_traces": hidden_segment.get("llm_traces", {}),
            "guard_warnings": hidden_segment.get("guard_warnings", warnings_visible),
            "decision_humaine": hidden_segment.get("decision_humaine", "non_revu"),
            "commentaire_humain": hidden_segment.get("commentaire_humain", ""),
            "enrichissement": enrich,
        }
        segments.append(segment)
        if repond_label and not enrich.get("repond_a"):
            unresolved_labels[sid] = repond_label

    _resolve_repond_labels(segments, unresolved_labels)
    return {
        "metadata": metadata,
        "preamble_original": markdown_text[: matches[0].start()].strip(),
        "locuteur_aliases": aliases,
        "segments": segments,
    }


def format_segment_header(segment: dict[str, Any]) -> str:
    return f"### {segment.get('start')} --> {segment.get('end')} | {segment.get('locuteur')}"
