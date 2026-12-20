"""Export processed transcripts."""
from __future__ import annotations

import csv
import html
import io
import json
from typing import Any

from .diff_utils import css, diff_html


def export_full_json(document: dict[str, Any]) -> str:
    return json.dumps(document, ensure_ascii=False, indent=2)


def export_corrections_jsonl(document: dict[str, Any]) -> str:
    lines: list[str] = []
    for segment in document.get("segments", []):
        for correction in segment.get("corrections", []):
            record = {
                "segment_id": segment.get("id"),
                "start": segment.get("start"),
                "end": segment.get("end"),
                "locuteur": segment.get("locuteur"),
                **correction,
            }
            lines.append(json.dumps(record, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")


def locuteur_display(document: dict[str, Any], locuteur: str | None) -> str:
    """Human-readable speaker label.

    If the user has given a name/role/pseudonym, only that label is displayed.
    The original L1/L2 code remains in JSON for traceability.
    """
    locuteur = str(locuteur or "?")
    aliases = document.get("locuteur_aliases") or {}
    alias = str(aliases.get(locuteur, "") or "").strip()
    return alias or locuteur


def segment_label(document: dict[str, Any], segment_id: str | None, max_chars: int = 42) -> str | None:
    if not segment_id:
        return None
    for segment in document.get("segments", []):
        if segment.get("id") == segment_id:
            text = segment.get("texte_final") or segment.get("texte_corrige_auto") or segment.get("texte_original") or ""
            text = " ".join(str(text).split())
            if len(text) > max_chars:
                text = text[: max_chars - 1].rstrip() + "…"
            start = str(segment.get("start") or "")
            # HH:MM:SS.xx -> HH:MM:SS for readability
            start_short = start.split(".")[0]
            return f"{locuteur_display(document, segment.get('locuteur'))}, {start_short} — « {text} »"
    return segment_id


def excerpt(value: Any, max_chars: int = 140) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= max_chars else text[: max_chars - 1].rstrip() + "…"


def yes_no(value: Any) -> str:
    return "oui" if bool(value) else "non"


def alert_from(segment: dict[str, Any]) -> dict[str, Any]:
    enrich = segment.get("enrichissement") or {}
    return enrich.get("alerte_diarisation") or {}


def proposed_split_segments(segment: dict[str, Any]) -> list[dict[str, Any]]:
    alert = alert_from(segment)
    proposals = alert.get("segments_proposes") or []
    if not isinstance(proposals, list) or not proposals:
        return []
    if not bool(alert.get("decoupage_recommande", False)):
        return []
    cleaned: list[dict[str, Any]] = []
    for i, proposal in enumerate(proposals, start=1):
        if not isinstance(proposal, dict):
            continue
        text = proposal.get("texte") or proposal.get("text") or ""
        locuteur = proposal.get("locuteur_propose") or proposal.get("locuteur") or segment.get("locuteur")
        if not str(text).strip():
            continue
        cleaned.append(
            {
                "id": f"{segment.get('id')}_{i}",
                "start": segment.get("start"),
                "end": segment.get("end"),
                "locuteur": locuteur,
                "texte": str(text).strip(),
                "parent_id": segment.get("id"),
            }
        )
    return cleaned


def meaningful_theme(value: Any) -> str:
    theme = str(value or "").strip()
    if not theme or theme.lower() in {"incertain", "inconnu", "general", "général", "thème général"}:
        return ""
    return theme


def should_show_theme_section(segment: dict[str, Any], current_theme: str | None) -> str:
    enrich = segment.get("enrichissement") or {}
    theme = meaningful_theme(enrich.get("theme_section") or enrich.get("theme"))
    if not theme:
        return ""
    rupture = enrich.get("rupture_thematique_avant") is True
    if current_theme is None or (rupture and theme != current_theme):
        return theme
    return ""




def export_segments_rows(document: dict[str, Any]) -> list[dict[str, Any]]:
    """Rows used by CSV exports."""
    rows: list[dict[str, Any]] = []
    for segment in document.get("segments", []):
        enrich = segment.get("enrichissement") or {}
        second = enrich.get("second_degre") or {}
        alert = enrich.get("alerte_diarisation") or {}
        text = segment.get("texte_final") or segment.get("texte_corrige_auto") or segment.get("texte_original") or ""
        rows.append(
            {
                "Début": segment.get("start"),
                "Fin": segment.get("end"),
                "Locuteur": locuteur_display(document, segment.get("locuteur")),
                "Extrait": excerpt(text, 150),
                "Acte": enrich.get("acte_dialogue") or "",
                "Répond à": segment_label(document, enrich.get("repond_a"), max_chars=36) or "",
                "Thème": enrich.get("theme_section") or enrich.get("theme") or "",
                "Second degré": second.get("label") or "",
                "À vérifier": yes_no(alert.get("a_verifier_audio") or bool(segment.get("guard_warnings"))),
                "Décision": segment.get("decision_humaine") or "",
            }
        )
    return rows

def export_segments_csv(document: dict[str, Any]) -> str:
    """CSV lisible pour l'analyse.

    The app encodes this string as UTF-8 with BOM. Separator is a comma,
    matching the v10 export because it is split correctly by the user's
    spreadsheet preview.
    """
    output = io.StringIO()
    fieldnames = [
        "Début",
        "Fin",
        "Locuteur",
        "Extrait",
        "Acte",
        "Répond à",
        "Thème",
        "Second degré",
        "À vérifier",
        "Décision",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames, delimiter=",")
    writer.writeheader()
    for row in export_segments_rows(document):
        writer.writerow(row)
    return output.getvalue()

def annotation_lines(document: dict[str, Any], segment: dict[str, Any]) -> list[str]:
    enrich = segment.get("enrichissement") or {}
    second = enrich.get("second_degre") or {}
    alert = alert_from(segment)
    annotations: list[str] = []
    if enrich.get("acte_dialogue"):
        annotations.append(f"acte : {enrich.get('acte_dialogue')}")
    if enrich.get("repond_a"):
        annotations.append("répond à : " + (segment_label(document, enrich.get("repond_a")) or str(enrich.get("repond_a"))))
    if enrich.get("rupture_thematique_avant"):
        annotations.append("rupture thématique avant ce passage")
    if second.get("label") and second.get("label") != "non_detecte":
        indices = second.get("indices") or []
        detail = f" ; indices : {', '.join(indices)}" if indices else ""
        annotations.append(f"second degré : {second.get('label')}{detail}")
    # Display only user-relevant warnings.
    warnings = [w for w in (segment.get("guard_warnings") or []) if "frontiere_reparee_auto" not in str(w)]
    if warnings:
        annotations.append("à contrôler : " + ", ".join(warnings))
    if alert.get("type_alerte") and alert.get("type_alerte") != "aucune" and not proposed_split_segments(segment):
        type_alerte = alert.get("type_alerte")
        if type_alerte == "chevauchement_possible":
            annotations.append("chevauchement possible : vérifier l'audio")
        elif type_alerte == "segment_non_fiable":
            annotations.append("segment non fiable : vérifier l'audio")
        elif alert.get("a_verifier_audio"):
            annotations.append("passage à vérifier avec l'audio")
    return annotations




def export_readable_markdown(document: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Transcription corrigée et enrichie")
    lines.append("")
    lines.append("> Version générée automatiquement. Les passages signalés restent à valider si nécessaire.")
    lines.append("")
    meta = document.get("metadata", {})
    lines.append("## Résumé")
    lines.append("")
    lines.append(f"- fichier source : {meta.get('source_name', '')}")
    source_count = meta.get('segments_source_count')
    after_count = len(document.get('segments', []))
    if source_count:
        lines.append(f"- segments source : {source_count}")
        lines.append(f"- segments après normalisation : {after_count}")
    else:
        lines.append(f"- segments : {after_count}")
    lines.append(f"- modèle de correction : {meta.get('model_correction', '')}")
    lines.append(f"- modèle d'enrichissement : {meta.get('model_enrichissement', '')}")
    lines.append("")
    aliases = document.get("locuteur_aliases") or {}
    if aliases:
        lines.append("## Locuteurs")
        lines.append("")
        for loc, alias in sorted(aliases.items()):
            if str(alias).strip():
                lines.append(f"- {loc} : {alias}")
        lines.append("")
    lines.append("## Transcription")
    lines.append("")
    current_theme: str | None = None
    for segment in document.get("segments", []):
        text = segment.get("texte_final") or segment.get("texte_corrige_auto") or segment.get("texte_original") or ""
        split = proposed_split_segments(segment)
        if not segment.get("is_info"):
            theme_to_show = should_show_theme_section(segment, current_theme)
            if theme_to_show:
                if current_theme is not None:
                    lines.append("---")
                    lines.append("")
                lines.append(f"### Thème : {theme_to_show}")
                lines.append("")
                current_theme = theme_to_show
        if split:
            lines.append(f"### {segment.get('start')} --> {segment.get('end')} | DÉCOUPAGE PROPOSÉ")
            lines.append("")
            lines.append("〔découpage proposé automatiquement ; vérifier avec l'audio si nécessaire〕")
            lines.append("")
            for sub in split:
                lines.append(f"**{locuteur_display(document, sub.get('locuteur'))}** : {sub.get('texte')}")
            lines.append("")
            continue
        lines.append(f"### {segment.get('start')} --> {segment.get('end')} | {locuteur_display(document, segment.get('locuteur'))}")
        lines.append("")
        lines.append(str(text).strip())
        lines.append("")
        annotations = annotation_lines(document, segment)
        if annotations:
            lines.append("> " + " | ".join(annotations))
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def export_highlight_html(document: dict[str, Any]) -> str:
    body: list[str] = []
    body.append("<h1>Transcription corrigée avec corrections surlignées</h1>")
    body.append("<p>Survolez les passages surlignés pour voir la version avant correction.</p>")
    for segment in document.get("segments", []):
        original = segment.get("texte_original", "")
        final = segment.get("texte_final") or segment.get("texte_corrige_auto") or original
        body.append(
            f"<section class='segment'><h2>{html.escape(str(segment.get('start')))} → {html.escape(str(segment.get('end')))} | {html.escape(locuteur_display(document, segment.get('locuteur')))}</h2>"
        )
        body.append("<p>" + diff_html(original, final) + "</p>")
        if segment.get("corrections"):
            body.append("<details><summary>Corrections proposées</summary><ul>")
            for corr in segment.get("corrections", []):
                before = html.escape(str(corr.get("avant", "")))
                after = html.escape(str(corr.get("apres", "")))
                source = html.escape(str(corr.get("source", "")))
                body.append(f"<li><code>{before}</code> → <code>{after}</code> <em>{source}</em></li>")
            body.append("</ul></details>")
        body.append("</section>")
    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>Transcription corrigée</title><style>{css()}</style></head>
<body>{''.join(body)}</body></html>"""
