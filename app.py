"""Streamlit app for automatic post-correction and human validation."""
from __future__ import annotations

import hashlib
import io
import json
import re
import unicodedata
import zipfile
from copy import deepcopy
from difflib import SequenceMatcher
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.config import load_settings
from src.diff_utils import diff_html
from src.exporters import (
    export_corrections_jsonl,
    export_full_json,
    export_highlight_html,
    export_readable_markdown,
    export_segments_csv,
    locuteur_display as export_locuteur_display,
    segment_label,
)
from src.glossary import (
    flatten_for_simple_table,
    load_glossary,
    save_glossary,
    unflatten_from_simple_table,
)
from src.memory import (
    append_memory_dedup,
    decision_to_memory_record,
    load_memory,
    reusable_memory_record,
    save_memory,
)
from src.pipeline import process_document
from src.parser import import_enriched_markdown, is_enriched_markdown
from src.segment_utils import (
    boundary_suspicion_reasons,
    format_time_seconds,
    merge_segment_dicts,
    parse_time_seconds,
    suggest_leading_boundary_fragment,
    suggest_sentence_split,
    suggest_trailing_boundary_fragment,
    transfer_boundary_fragment,
)

load_dotenv()
settings = load_settings()

DATA_DIR = Path("data")
GLOSSARY_PATH = DATA_DIR / "glossaire.json"
MEMORY_PATH = DATA_DIR / "correction_memory.jsonl"

MODEL_CORRECTION = settings.model_correction
MODEL_ENRICHISSEMENT = settings.model_enrichissement
DEFAULT_LLM_CORRECTION_MODE = "relevant_only"
DEFAULT_ENRICHISSEMENT_MODE = "all"

st.set_page_config(page_title="Post-correction de transcription", layout="wide")

st.markdown(
    """
<style>
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
.block-container {
    max-width: 100% !important;
    padding-left: 1.4rem !important;
    padding-right: 1.4rem !important;
    padding-top: 1rem !important;
}
.stApp { font-size: 17px; }
h1 { font-size: 2.15rem !important; }
h2 { font-size: 1.55rem !important; }
h3 { font-size: 1.20rem !important; }
div[data-testid="stMarkdownContainer"] p,
div[data-testid="stCaptionContainer"],
div[data-testid="stAlertContainer"] p {
    font-size: 1.02rem;
    line-height: 1.52;
}
textarea, input, .stTextArea textarea {
    font-size: 1.00rem !important;
}
.stButton button, .stDownloadButton button {
    font-size: 1rem !important;
    min-height: 2.45rem;
}
.transcription-list-marker { display: none; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.transcription-list-marker) div[data-testid="stButton"] {
    width: 100% !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.transcription-list-marker) div[data-testid="stButton"] > button {
    display: block !important;
    width: 100% !important;
    height: auto !important;
    min-height: 0 !important;
    padding: 0.78rem 0.90rem !important;
    margin: 0 0 0.52rem 0 !important;
    text-align: left !important;
    border-radius: 0.45rem !important;
    border-left-width: 5px !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.transcription-list-marker) div[data-testid="stButton"] > button > div,
div[data-testid="stVerticalBlockBorderWrapper"]:has(.transcription-list-marker) div[data-testid="stButton"] > button div[data-testid="stMarkdownContainer"],
div[data-testid="stVerticalBlockBorderWrapper"]:has(.transcription-list-marker) div[data-testid="stButton"] > button p,
div[data-testid="stVerticalBlockBorderWrapper"]:has(.transcription-list-marker) div[data-testid="stButton"] > button span {
    display: block !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    white-space: pre-wrap !important;
    text-align: left !important;
    overflow-wrap: anywhere !important;
    justify-content: flex-start !important;
    align-items: flex-start !important;
    font-size: 1.00rem !important;
    line-height: 1.52 !important;
}
.diff-box {
    border: 1px solid #ddd;
    border-radius: 8px;
    padding: 0.72rem;
    white-space: pre-wrap;
    background: #fff;
    max-height: 230px;
    overflow-y: auto;
}
.small-note { color: #666; font-size: 0.90rem; }
.current-version-toggle-marker { display: none; }
div[data-testid="stVerticalBlock"]:has(.current-version-toggle-marker) div[data-testid="stCheckbox"] p {
    white-space: nowrap !important;
    font-size: 0.96rem !important;
}
/* Rouge comme couleur de sélection principale. Best effort car Streamlit encapsule certains composants. */
.stRadio label:has(input:checked),
.stCheckbox label:has(input:checked) {
    color: #b00020 !important;
    font-weight: 700 !important;
}
div[data-baseweb="radio"] div[aria-checked="true"],
div[data-baseweb="checkbox"] div[aria-checked="true"] {
    border-color: #b00020 !important;
    background-color: #b00020 !important;
}
button[kind="primary"], .stButton button[kind="primary"] {
    border-color: #b00020 !important;
}
/* Best effort: limite les animations visuelles pendant les reruns Streamlit. */
.stApp, .block-container, [data-testid="stAppViewContainer"], [data-testid="stVerticalBlock"] {
    transition: none !important;
    animation: none !important;
    filter: none !important;
}
[data-testid="stStatusWidget"], [data-testid="stDecoration"] {
    visibility: hidden !important;
}
.diff-box mark.ins { background: #d7ffd7; color: #146c2e; padding: 0 0.12rem; border-radius: 0.18rem; }
.diff-box mark.del_text { background: #ffd9d9; color: #9b1c1c; text-decoration: line-through; padding: 0 0.12rem; border-radius: 0.18rem; }
.diff-box .arrow { color: #777; margin: 0 0.18rem; }
</style>
""",
    unsafe_allow_html=True,
)

st.title("Post-correction et enrichissement de transcriptions")

STATUTS = {
    "non_revu": "Non revu",
    "accepter": "Accepté",
    "conserver": "Conservé",
    "modifier": "Modifié",
    "a_verifier": "À vérifier",
}
STATUT_ICONS = {
    "non_revu": "⚪",
    "accepter": "✅",
    "conserver": "↩️",
    "modifier": "✏️",
    "a_verifier": "⚠️",
}
ETATS_TEXTE = {
    "non_revu": "Non revu",
    "version_automatique": "Version automatique retenue",
    "version_modifiee": "Version modifiée retenue",
    "version_originale": "Version originale retenue",
}
ACTES = {
    "question": "Question",
    "reponse": "Réponse",
    "affirmation": "Affirmation",
    "acquiescement": "Acquiescement",
    "instruction": "Instruction",
    "autre": "Autre",
    "incertain": "Incertain",
}
SECOND_DEGRE = {
    "non_detecte": "Non détecté",
    "possible": "Possible",
    "probable": "Probable",
    "incertain": "Incertain",
}


def safe_prefix(name: str) -> str:
    stem = Path(name).stem
    stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return stem or "transcription"


def human_validation_records(document: dict[str, Any]) -> list[dict[str, Any]]:
    """Retourne le journal humain propre au document courant."""
    records = document.get("journal_validations_humaines")
    if not isinstance(records, list):
        records = []
        document["journal_validations_humaines"] = records
    return records


def human_validation_jsonl(document: dict[str, Any]) -> str:
    """Sérialise uniquement les validations du document courant."""
    lines = [
        json.dumps(record, ensure_ascii=False)
        for record in human_validation_records(document)
        if isinstance(record, dict)
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def append_human_validation(document: dict[str, Any], record: dict[str, Any]) -> None:
    """Ajoute une validation au document courant, sans journal global."""
    human_validation_records(document).append(deepcopy(record))


def select_segment(index: int) -> None:
    """Sélectionne un passage avant le rendu Streamlit suivant.

    Avec on_click, la sélection est mise à jour avant que Streamlit ne reconstruise
    la liste de gauche. Le bouton sélectionné et le panneau de droite restent donc
    synchronisés.
    """
    st.session_state["selected_segment_index"] = index


@st.cache_data(show_spinner=False)
def build_export_bundle(document_json: str) -> dict[str, str]:
    """Prépare les exports lourds une seule fois tant que le document ne change pas."""
    document = json.loads(document_json)
    return {
        "json": export_full_json(document),
        "markdown": export_readable_markdown(document),
        "html": export_highlight_html(document),
        "auto_jsonl": export_corrections_jsonl(document),
        "csv": export_segments_csv(document),
    }


@st.cache_data(show_spinner=False)
def build_export_zip(
    prefix: str,
    json_text: str,
    markdown_text: str,
    html_text: str,
    csv_text: str,
    auto_jsonl_text: str,
    human_jsonl_text: str,
) -> bytes:
    """Regroupe les exports courants dans une archive ZIP en mémoire."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{prefix}_final.md", markdown_text)
        archive.writestr(f"{prefix}_surligne.html", html_text)
        archive.writestr(f"{prefix}_segments.csv", "\ufeff" + csv_text)
        archive.writestr(f"{prefix}_processed.json", json_text)
        archive.writestr(f"{prefix}_corrections_auto.jsonl", auto_jsonl_text)
        if human_jsonl_text:
            archive.writestr(f"{prefix}_validations_humaines.jsonl", human_jsonl_text)
    return buffer.getvalue()


def make_downloads(document: dict[str, Any], prefix: str = "transcription", key_prefix: str = "downloads") -> None:
    prefix = safe_prefix(prefix)
    # Initialise le journal propre au document avant de produire le JSON complet.
    human_validation_records(document)
    # Les exports Markdown/HTML/CSV peuvent être coûteux ; on les met en cache
    # pour que le simple changement de passage sélectionné reste plus réactif.
    document_json_for_cache = json.dumps(document, ensure_ascii=False, sort_keys=True)
    bundle = build_export_bundle(document_json_for_cache)
    json_text = bundle["json"]
    md_text = bundle["markdown"]
    html_text = bundle["html"]
    auto_jsonl_text = bundle["auto_jsonl"]
    human_jsonl_text = human_validation_jsonl(document)
    csv_bytes = bundle["csv"].encode("utf-8-sig")

    col1, col2, col3 = st.columns(3)
    col1.download_button("Markdown final", md_text, f"{prefix}_final.md", "text/markdown", key=f"{key_prefix}_md", use_container_width=True)
    col2.download_button("HTML surligné", html_text, f"{prefix}_surligne.html", "text/html", key=f"{key_prefix}_html", use_container_width=True)
    col3.download_button("Segments CSV", csv_bytes, f"{prefix}_segments.csv", "text/csv", key=f"{key_prefix}_csv", use_container_width=True)

    col5, col6, col7 = st.columns(3)
    col5.download_button("JSON complet", json_text, f"{prefix}_processed.json", "application/json", key=f"{key_prefix}_json", use_container_width=True)
    col6.download_button("Corrections auto JSONL", auto_jsonl_text, f"{prefix}_corrections_auto.jsonl", "application/jsonl", key=f"{key_prefix}_auto_jsonl", use_container_width=True)
    if human_jsonl_text:
        col7.download_button("Validations humaines JSONL", human_jsonl_text, f"{prefix}_validations_humaines.jsonl", "application/jsonl", key=f"{key_prefix}_human_jsonl", use_container_width=True)
    else:
        col7.button("Validations humaines JSONL", disabled=True, use_container_width=True, key=f"{key_prefix}_human_jsonl_disabled")

    zip_bytes = build_export_zip(
        prefix,
        json_text,
        md_text,
        html_text,
        bundle["csv"],
        auto_jsonl_text,
        human_jsonl_text,
    )
    st.download_button(
        "Télécharger tous les fichiers (.zip)",
        zip_bytes,
        f"{prefix}_exports.zip",
        "application/zip",
        key=f"{key_prefix}_zip_all",
        use_container_width=True,
    )


def document_from_upload(uploaded_file) -> dict[str, Any]:
    name = uploaded_file.name
    # getvalue() ne déplace pas le curseur du fichier Streamlit et permet de
    # calculer une signature stable sans relire/réimporter le document à chaque clic.
    content = uploaded_file.getvalue().decode("utf-8")
    if name.endswith(".json"):
        value = json.loads(content)
        if not isinstance(value, dict) or "segments" not in value:
            raise ValueError("Le JSON chargé ne semble pas être un processed.json valide.")
        human_validation_records(value)
        return value
    if name.endswith(".md"):
        # A Markdown previously exported by this application contains structured
        # annotations that must be restored instead of recomputed or discarded.
        if is_enriched_markdown(content):
            document = import_enriched_markdown(content, source_name=name)
        else:
            document = process_document(
                markdown_text=content,
                source_name=name,
                use_llm=False,
                llm_correction_mode="none",
                enrichissement_mode="none",
            )
        human_validation_records(document)
        return document
    raise ValueError("Format non supporté : charger un fichier .md ou .json.")


def current_doc_for_editor() -> dict[str, Any] | None:
    return st.session_state.get("edit_document") or st.session_state.get("auto_document")


def update_indices(document: dict[str, Any]) -> None:
    for i, seg in enumerate(document.get("segments", [])):
        seg["index"] = i
        seg.setdefault("id", f"seg_{i + 1:04d}")
    document.setdefault("locuteur_aliases", {})


def all_locuteurs(document: dict[str, Any]) -> list[str]:
    values = set()
    for seg in document.get("segments", []):
        loc = seg.get("locuteur") or seg.get("locuteur_original")
        if loc:
            values.add(str(loc))
    if not values:
        values = {"L1"}
    return sorted(values)


def locuteur_option_label(document: dict[str, Any], locuteur: str) -> str:
    return export_locuteur_display(document, locuteur)


def clean_text_preview(text: str, length: int = 430) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= length:
        return text
    return text[: length - 1].rstrip() + "…"


def adaptive_text_area_height(
    text: str,
    *,
    min_height: int = 150,
    max_height: int = 360,
    chars_per_line: int = 88,
) -> int:
    """Calcule une hauteur stable d'après le texte déjà chargé ou enregistré."""
    content = str(text or "")
    visual_lines = 0
    for line in content.splitlines() or [""]:
        visual_lines += max(1, (len(line) + chars_per_line - 1) // chars_per_line)
    estimated = 66 + visual_lines * 24
    return max(min_height, min(max_height, estimated))


def text_state_for_filter(segment: dict[str, Any]) -> str:
    """Retourne l'état textuel actuel utilisé par le filtre de navigation."""
    ensure_text_version_fields(segment)
    decision = str(segment.get("decision_humaine") or "non_revu")
    if decision in {"non_revu", "a_verifier"}:
        return "non_revu"
    if not bool(segment.get("utiliser_version_actuelle", True)):
        return "version_originale"
    original = str(segment.get("texte_original") or "")
    automatic = str(segment.get("texte_corrige_auto") or original)
    current = str(segment.get("texte_version_actuelle") or automatic)
    return "version_automatique" if current == automatic else "version_modifiee"


def segment_button_label(document: dict[str, Any], segment: dict[str, Any], index: int) -> str:
    enrich = segment.get("enrichissement") or {}
    acte = enrich.get("acte_dialogue", "incertain")
    statut = segment.get("decision_humaine", "non_revu")
    icon = STATUT_ICONS.get(statut, "⚪")
    locuteur = segment.get("locuteur") or segment.get("locuteur_original", "?")
    text = segment.get("texte_final") or segment.get("texte_corrige_auto") or segment.get("texte_original") or ""
    return (
        f"{icon} {index + 1}. {segment.get('start')} → {segment.get('end')} | "
        f"{locuteur_option_label(document, locuteur)} | {ACTES.get(acte, acte)}\n\n"
        f"{clean_text_preview(text)}"
    )


def normalise_enrichissement(segment: dict[str, Any]) -> dict[str, Any]:
    enrich = segment.setdefault("enrichissement", {})
    if not isinstance(enrich, dict):
        enrich = {}
        segment["enrichissement"] = enrich
    enrich.setdefault("acte_dialogue", "incertain")
    enrich.setdefault("repond_a", None)
    enrich.setdefault("theme", "")
    enrich.setdefault("rupture_thematique_avant", False)
    second = enrich.get("second_degre")
    if not isinstance(second, dict):
        second = {"label": second if isinstance(second, str) else "non_detecte", "indices": []}
    second.setdefault("label", "non_detecte")
    second.setdefault("indices", [])
    enrich["second_degre"] = second
    return enrich


def ensure_text_version_fields(segment: dict[str, Any]) -> None:
    """Initialise les deux versions éditables d'un passage.

    ``texte_original`` reste immuable. ``texte_version_actuelle`` conserve la
    correction automatique puis les éventuelles modifications humaines.
    ``texte_final`` correspond à la version actuellement retenue pour les exports.
    """
    original = str(segment.get("texte_original") or segment.get("texte") or "")
    automatic = str(segment.get("texte_corrige_auto") or original)
    decision = str(segment.get("decision_humaine") or "non_revu")

    if "texte_version_actuelle" not in segment:
        if decision == "conserver":
            segment["texte_version_actuelle"] = automatic
        else:
            segment["texte_version_actuelle"] = str(
                segment.get("texte_final") or automatic
            )

    if "utiliser_version_actuelle" not in segment:
        segment["utiliser_version_actuelle"] = decision != "conserver"

    segment.setdefault("texte_original", original)
    segment.setdefault("texte_corrige_auto", automatic)
    selected = (
        str(segment.get("texte_version_actuelle") or automatic)
        if bool(segment.get("utiliser_version_actuelle", True))
        else original
    )
    segment.setdefault("texte_final", selected)


def editor_text_widget_keys(segment: dict[str, Any], index: int) -> dict[str, str]:
    """Retourne les clés Streamlit partagées par les onglets de l'éditeur."""
    suffix = f"{segment.get('id')}_{index}"
    return {
        "toggle": f"use_current_{suffix}",
        "mode": f"active_text_mode_{suffix}",
        "text": f"text_{suffix}",
        "current_draft": f"current_text_draft_{suffix}",
        "original_draft": f"original_text_draft_{suffix}",
        "split_part1": f"split_part1_{suffix}",
        "split_part2": f"split_part2_{suffix}",
    }


def initialise_editor_text_state(segment: dict[str, Any], index: int) -> dict[str, str]:
    """Initialise le brouillon partagé sans écraser une saisie non enregistrée."""
    ensure_text_version_fields(segment)
    keys = editor_text_widget_keys(segment, index)
    original = str(segment.get("texte_original") or "")
    current = str(segment.get("texte_version_actuelle") or segment.get("texte_corrige_auto") or original)
    use_current = bool(segment.get("utiliser_version_actuelle", True))

    st.session_state.setdefault(keys["toggle"], use_current)
    st.session_state.setdefault(keys["mode"], use_current)
    st.session_state.setdefault(keys["current_draft"], current)
    st.session_state.setdefault(keys["original_draft"], original)
    active = (
        st.session_state[keys["current_draft"]]
        if st.session_state[keys["toggle"]]
        else st.session_state[keys["original_draft"]]
    )
    st.session_state.setdefault(keys["text"], active)
    if keys["split_part1"] not in st.session_state or keys["split_part2"] not in st.session_state:
        part1, part2 = suggest_sentence_split(str(active))
        st.session_state.setdefault(keys["split_part1"], part1)
        st.session_state.setdefault(keys["split_part2"], part2)
    return keys


def switch_editor_text_source(segment_id: str, index: int) -> None:
    """Affiche l'original ou la version actuelle sans perdre le brouillon opposé."""
    document = current_doc_for_editor()
    if not document:
        return
    segments = document.get("segments", [])
    if index < 0 or index >= len(segments):
        return
    segment = segments[index]
    if str(segment.get("id")) != str(segment_id):
        return

    keys = editor_text_widget_keys(segment, index)
    previous_mode = bool(st.session_state.get(keys["mode"], segment.get("utiliser_version_actuelle", True)))
    active_value = str(st.session_state.get(keys["text"], ""))
    if previous_mode:
        st.session_state[keys["current_draft"]] = active_value
    else:
        st.session_state[keys["original_draft"]] = active_value

    new_mode = bool(st.session_state.get(keys["toggle"], True))
    new_value = str(
        st.session_state.get(
            keys["current_draft"] if new_mode else keys["original_draft"],
            segment.get("texte_version_actuelle") if new_mode else segment.get("texte_original", ""),
        )
    )
    st.session_state[keys["text"]] = new_value
    part1, part2 = suggest_sentence_split(new_value)
    st.session_state[keys["split_part1"]] = part1
    st.session_state[keys["split_part2"]] = part2
    st.session_state[keys["mode"]] = new_mode


def clear_editor_widget_states() -> None:
    """Supprime les brouillons d'un ancien document lors d'un nouvel import."""
    prefixes = (
        "use_current_",
        "active_text_mode_",
        "current_text_draft_",
        "original_text_draft_",
        "text_",
        "split_part1_",
        "split_part2_",
        "loc_",
        "acte_",
        "repond_",
        "theme_",
        "rupture_",
        "second_",
        "save_text_notice_",
        "save_annotations_notice_",
    )
    for key in list(st.session_state):
        if key.startswith(prefixes):
            st.session_state.pop(key, None)


def infer_text_decision(segment: dict[str, Any], use_current: bool) -> str:
    """Déduit la décision textuelle à partir de la version réellement retenue."""
    if not use_current:
        return "conserver"
    automatic = str(segment.get("texte_corrige_auto") or segment.get("texte_original") or "")
    current = str(segment.get("texte_version_actuelle") or "")
    return "accepter" if current == automatic else "modifier"


def save_editor_segment(segment_id: str, index: int, notice_key: str | None = None) -> None:
    """Enregistre ensemble le texte, le locuteur et les annotations du passage."""
    document = current_doc_for_editor()
    if not document:
        return
    segments = document.get("segments", [])
    if index < 0 or index >= len(segments):
        return
    segment = segments[index]
    if str(segment.get("id")) != str(segment_id):
        return

    ensure_text_version_fields(segment)
    keys = editor_text_widget_keys(segment, index)
    original = str(segment.get("texte_original") or "")
    automatic = str(segment.get("texte_corrige_auto") or original)
    text_draft = str(st.session_state.get(keys["text"], ""))
    use_current = bool(st.session_state.get(keys["toggle"], True))

    # Le texte original reste immuable. Si l'utilisateur modifie l'original
    # affiché puis enregistre, cette saisie devient une version actuelle.
    if not use_current and text_draft != original:
        use_current = True
        current_version = text_draft
    elif use_current:
        current_version = text_draft
    else:
        current_version = str(segment.get("texte_version_actuelle") or automatic)

    final_text = current_version if use_current else original
    text_before = str(segment.get("texte_final") or original)
    speaker_before = str(segment.get("locuteur") or segment.get("locuteur_original") or "")

    segment["texte_version_actuelle"] = current_version
    segment["utiliser_version_actuelle"] = use_current
    segment["texte_final"] = final_text
    segment["locuteur"] = st.session_state.get(
        f"loc_{segment_id}_{index}",
        segment.get("locuteur") or segment.get("locuteur_original"),
    )

    enrich = normalise_enrichissement(segment)
    enrich["acte_dialogue"] = st.session_state.get(
        f"acte_{segment_id}_{index}", enrich.get("acte_dialogue", "incertain")
    )
    enrich["repond_a"] = st.session_state.get(
        f"repond_{segment_id}_{index}", enrich.get("repond_a")
    )
    enrich["theme"] = st.session_state.get(
        f"theme_{segment_id}_{index}", enrich.get("theme", "")
    )
    enrich["rupture_thematique_avant"] = bool(
        st.session_state.get(
            f"rupture_{segment_id}_{index}",
            enrich.get("rupture_thematique_avant", False),
        )
    )
    enrich["second_degre"]["label"] = st.session_state.get(
        f"second_{segment_id}_{index}",
        enrich.get("second_degre", {}).get("label", "non_detecte"),
    )

    decision = infer_text_decision(segment, use_current)
    segment["decision_humaine"] = decision
    segments[index] = segment
    update_indices(document)

    validation_record = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "segment_id": segment.get("id"),
        "start": segment.get("start"),
        "end": segment.get("end"),
        "decision_humaine": decision,
        "utiliser_version_actuelle": use_current,
        "texte_original": original,
        "texte_corrige_auto": automatic,
        "texte_avant_validation": text_before,
        "texte_apres_validation": final_text,
        "locuteur_avant_validation": speaker_before,
        "locuteur_apres_validation": segment.get("locuteur", ""),
        "acte_dialogue": enrich.get("acte_dialogue"),
        "repond_a": enrich.get("repond_a"),
        "theme": enrich.get("theme"),
        "rupture_thematique_avant": enrich.get("rupture_thematique_avant"),
        "second_degre": enrich.get("second_degre", {}).get("label"),
    }
    append_human_validation(document, validation_record)
    if reusable_memory_record(segment, decision):
        append_memory_dedup(
            MEMORY_PATH, decision_to_memory_record(segment, decision)
        )

    # Le callback s'exécute avant le nouveau rendu : les widgets peuvent donc
    # être resynchronisés sans provoquer d'erreur de session_state.
    st.session_state[keys["toggle"]] = use_current
    st.session_state[keys["mode"]] = use_current
    st.session_state[keys["current_draft"]] = current_version
    st.session_state[keys["original_draft"]] = original
    st.session_state[keys["text"]] = final_text
    part1, part2 = suggest_sentence_split(final_text)
    st.session_state[keys["split_part1"]] = part1
    st.session_state[keys["split_part2"]] = part2
    if notice_key:
        st.session_state[notice_key] = True


def format_repond_option(option: str | None, document: dict[str, Any]) -> str:
    if option is None:
        return "Aucune question associée"
    return segment_label(document, option) or str(option)


def shorten(value: Any, n: int = 90) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def memory_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        rows.append(
            {
                "Supprimer": False,
                "id": record.get("id", ""),
                "actif": bool(record.get("actif", True)),
                "type": record.get("type", ""),
                "avant": shorten(record.get("avant") or record.get("texte_original"), 100),
                "apres": shorten(record.get("apres") or record.get("texte_final_humain"), 100),
                "occurrences": int(record.get("occurrences", 1) or 1),
                "derniere": record.get("date_derniere_occurrence") or record.get("date", ""),
            }
        )
    return rows


def apply_memory_editor_rows(records: list[dict[str, Any]], edited_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply editable fields without deleting rows.

    Deletion is handled by the dedicated button so that ticking a row does not
    silently remove it when the user only wants to save active/inactive states.
    """
    by_id = {r.get("id"): dict(r) for r in records}
    kept: list[dict[str, Any]] = []
    for row in edited_rows:
        rid = row.get("id")
        if not rid or rid not in by_id:
            continue
        record = by_id[rid]
        record["actif"] = bool(row.get("actif", True))
        kept.append(record)
    return kept


def confirm_dialog(title: str, text: str, confirm_label: str, state_key: str, action) -> None:
    def body() -> None:
        st.write(text)
        c1, c2 = st.columns(2)
        if c1.button(confirm_label, type="primary", use_container_width=True, key=f"{state_key}_confirm_button"):
            action()
            st.session_state[state_key] = False
            st.rerun()
        if c2.button("Annuler", use_container_width=True, key=f"{state_key}_cancel_button"):
            st.session_state[state_key] = False
            st.rerun()

    if hasattr(st, "dialog"):
        @st.dialog(title)
        def _dialog():
            body()
        _dialog()
    else:
        st.warning(title)
        body()


def _normalise_for_split_comparison(value: str) -> str:
    """Normalise uniquement les espaces pour détecter une vraie modification."""
    return " ".join(str(value or "").split())


def _join_split_parts(part1: str, part2: str) -> tuple[str, int]:
    """Reconstruit le texte utilisé comme référence et retourne la frontière."""
    left = str(part1 or "").strip()
    right = str(part2 or "").strip()
    if not left:
        return right, 0
    if not right:
        return left, len(left)
    combined = f"{left} {right}"
    return combined, len(left)


def _map_boundary_between_versions(source: str, target: str, boundary: int) -> int:
    """Projette une frontière d'une version textuelle vers une autre version."""
    source_value = str(source or "")
    target_value = str(target or "")
    if not target_value:
        return 0
    if not source_value:
        return max(0, min(len(target_value), boundary))

    boundary = max(0, min(len(source_value), boundary))
    matcher = SequenceMatcher(None, source_value, target_value, autojunk=False)
    last_target = 0
    mapped = len(target_value)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if boundary < i1:
            mapped = last_target
            break
        if tag == "insert":
            if boundary == i1:
                last_target = j2
            continue
        if i1 <= boundary <= i2:
            if tag == "equal":
                mapped = j1 + (boundary - i1)
            elif tag == "replace":
                span_source = max(i2 - i1, 1)
                ratio = (boundary - i1) / span_source
                mapped = j1 + int(round((j2 - j1) * ratio))
            else:  # delete
                mapped = j1
            break
        last_target = j2
    return max(0, min(len(target_value), mapped))


def _snap_split_boundary(text: str, expected: int) -> int:
    """Ajuste une frontière estimée sans couper un mot ou une phrase complète."""
    value = str(text or "")
    if len(value) < 2:
        return max(0, min(len(value), expected))
    expected = max(1, min(len(value) - 1, expected))

    sentence_positions = [
        match.end()
        for match in re.finditer(r"[.!?…]+[\"'»”’\)\]]*(?:\s*〔[^〕]+〕)*\s+", value)
        if 0 < match.end() < len(value)
    ]
    sentence_window = max(28, min(140, int(len(value) * 0.12)))
    nearby_sentences = [
        position
        for position in sentence_positions
        if abs(position - expected) <= sentence_window
    ]
    if nearby_sentences:
        return min(nearby_sentences, key=lambda position: abs(position - expected))

    whitespace_positions = [
        match.end()
        for match in re.finditer(r"\s+", value)
        if 0 < match.end() < len(value) and abs(match.end() - expected) <= 35
    ]
    if whitespace_positions:
        return min(whitespace_positions, key=lambda position: abs(position - expected))
    return expected


def _split_parallel_version(source: str, target: str, source_boundary: int) -> tuple[str, str]:
    """Découpe une version parallèle à la frontière correspondante la plus proche."""
    target_value = str(target or "")
    if not target_value:
        return "", ""
    mapped = _map_boundary_between_versions(source, target_value, source_boundary)
    mapped = _snap_split_boundary(target_value, mapped)
    return target_value[:mapped].strip(), target_value[mapped:].strip()


def _unique_split_id(document: dict[str, Any], base: str) -> str:
    existing = {str(segment.get("id")) for segment in document.get("segments", [])}
    if base not in existing:
        return base
    counter = 2
    while f"{base}_{counter}" in existing:
        counter += 1
    return f"{base}_{counter}"


def estimate_split_time(segment: dict[str, Any], part1: str, part2: str) -> tuple[str, str, str, str]:
    """Retourne start1, end1, start2 et end2 pour un découpage manuel."""
    start = str(segment.get("start") or "00:00:00.00")
    end = str(segment.get("end") or start)
    start_s = parse_time_seconds(start)
    end_s = parse_time_seconds(end)
    if start_s is None or end_s is None or end_s <= start_s:
        return start, end, start, end
    len1 = max(len(part1.strip()), 1)
    len2 = max(len(part2.strip()), 1)
    ratio = len1 / (len1 + len2)
    split_s = start_s + (end_s - start_s) * ratio
    split = format_time_seconds(split_s)
    return start, split, split, end


def split_segment_in_document(
    document: dict[str, Any],
    index: int,
    part1: str,
    part2: str,
    locuteur1: str,
    locuteur2: str,
    use_current: bool | None = None,
) -> None:
    """Découpe un passage tout en conservant les versions avant/après correction."""
    segments = document.get("segments", [])
    if index < 0 or index >= len(segments):
        return

    parent = segments[index]
    ensure_text_version_fields(parent)
    parent_id = str(parent.get("id") or f"seg_{index + 1:04d}")
    original_text = str(parent.get("texte_original") or parent.get("texte") or "")
    automatic_text = str(parent.get("texte_corrige_auto") or original_text)
    current_text = str(parent.get("texte_version_actuelle") or automatic_text)
    raw_text = str(parent.get("texte") or original_text)
    saved_use_current = bool(parent.get("utiliser_version_actuelle", True))
    active_use_current = saved_use_current if use_current is None else bool(use_current)

    combined_input, split_boundary = _join_split_parts(part1, part2)
    active_before = current_text if active_use_current else original_text
    edited_during_split = (
        _normalise_for_split_comparison(combined_input)
        != _normalise_for_split_comparison(active_before)
    )

    if active_use_current or edited_during_split:
        current_parts = (str(part1 or "").strip(), str(part2 or "").strip())
        original_parts = _split_parallel_version(combined_input, original_text, split_boundary)
        automatic_parts = _split_parallel_version(combined_input, automatic_text, split_boundary)
        raw_parts = _split_parallel_version(combined_input, raw_text, split_boundary)
        result_use_current = True
    else:
        original_parts = (str(part1 or "").strip(), str(part2 or "").strip())
        automatic_parts = _split_parallel_version(combined_input, automatic_text, split_boundary)
        current_parts = _split_parallel_version(combined_input, current_text, split_boundary)
        raw_parts = _split_parallel_version(combined_input, raw_text, split_boundary)
        result_use_current = False

    start1, end1, start2, end2 = estimate_split_time(parent, part1, part2)
    first = deepcopy(parent)
    second = deepcopy(parent)
    first_id = _unique_split_id(document, f"{parent_id}_d1")
    second_id = _unique_split_id(document, f"{parent_id}_d2")

    parent_snapshot = {
        "id": parent_id,
        "texte_original": original_text,
        "texte_corrige_auto": automatic_text,
        "texte_version_actuelle": current_text,
        "texte_final": str(
            parent.get("texte_final")
            or (current_text if saved_use_current else original_text)
        ),
        "utiliser_version_actuelle": saved_use_current,
        "decision_humaine": parent.get("decision_humaine"),
        "start": parent.get("start"),
        "end": parent.get("end"),
    }

    children = (first, second)
    ids = (first_id, second_id)
    starts = (start1, start2)
    ends = (end1, end2)
    locuteurs = (locuteur1, locuteur2)
    for child_index, child in enumerate(children):
        child["id"] = ids[child_index]
        child["segment_parent_id"] = parent_id
        child["source_segment_id"] = parent.get("source_segment_id") or parent_id
        child["start"] = starts[child_index]
        child["end"] = ends[child_index]
        child["locuteur"] = locuteurs[child_index]
        child["texte"] = raw_parts[child_index]
        child["texte_original"] = original_parts[child_index]
        child["texte_corrige_auto"] = automatic_parts[child_index]
        child["texte_version_actuelle"] = current_parts[child_index]
        child["utiliser_version_actuelle"] = result_use_current
        child["texte_final"] = (
            current_parts[child_index]
            if result_use_current
            else original_parts[child_index]
        )
        child["decision_humaine"] = infer_text_decision(child, result_use_current)
        child["timestamp_estime"] = True
        child["parent_versions_avant_decoupage"] = parent_snapshot
        child.setdefault("normalisation_segments", []).append(
            "decoupage_manuel_editeur"
        )

    operation = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "type_operation": "decoupage_manuel_editeur",
        "segment_parent_id": parent_id,
        "segments_crees": [first_id, second_id],
        "versions_parent_avant_decoupage": parent_snapshot,
        "timecodes_estimes": True,
    }
    document.setdefault("journal_operations_structurelles", []).append(operation)
    segments[index:index + 1] = [first, second]
    update_indices(document)

def merge_segments_in_document(document: dict[str, Any], left_index: int, right_index: int) -> int:
    segments = document.get("segments", [])
    if left_index < 0 or right_index >= len(segments) or left_index >= right_index:
        return max(0, min(left_index, len(segments) - 1))
    merged = merge_segment_dicts(segments[left_index], segments[right_index], reason="fusion_manuelle_editeur")
    segments[left_index:right_index + 1] = [merged]
    update_indices(document)
    return left_index


def reset_navigation_filters() -> None:
    """Réinitialise les filtres avant l'instanciation des widgets Streamlit."""
    st.session_state["filter_locuteur"] = "Tous"
    st.session_state["filter_statut"] = "Tous"
    st.session_state["filter_acte"] = "Tous"
    st.session_state["filter_search"] = ""


def current_segment_text(segment: dict[str, Any]) -> str:
    """Retourne la version enregistrée actuellement retenue d'un passage."""
    ensure_text_version_fields(segment)
    return str(segment.get("texte_final") or segment.get("texte_original") or "")


def clear_text_widget_state(segment: dict[str, Any], index: int) -> None:
    """Évite qu'un ancien brouillon masque une opération déjà appliquée."""
    for key in editor_text_widget_keys(segment, index).values():
        st.session_state.pop(key, None)


def apply_manual_boundary_move(
    document: dict[str, Any],
    left_index: int,
    right_index: int,
    direction: str,
    fragment: str,
) -> int:
    """Applique et journalise une réattribution manuelle entre deux locuteurs."""
    segments = document.get("segments", [])
    if left_index < 0 or right_index >= len(segments) or right_index != left_index + 1:
        raise ValueError("La frontière sélectionnée n'est plus disponible.")

    left = segments[left_index]
    right = segments[right_index]
    left_before = current_segment_text(left)
    right_before = current_segment_text(right)
    left_after, right_after = transfer_boundary_fragment(
        left_before,
        right_before,
        direction,
        fragment,
    )

    left["texte_version_actuelle"] = left_after
    right["texte_version_actuelle"] = right_after
    left["texte_final"] = left_after
    right["texte_final"] = right_after
    left["utiliser_version_actuelle"] = True
    right["utiliser_version_actuelle"] = True
    warning = "frontière temporelle à vérifier après déplacement manuel"
    for seg in (left, right):
        operations = seg.setdefault("normalisation_segments", [])
        if "reattribution_manuelle_frontiere" not in operations:
            operations.append("reattribution_manuelle_frontiere")
        warnings = seg.setdefault("guard_warnings", [])
        if warning not in warnings:
            warnings.append(warning)
        seg["frontiere_temporelle_a_verifier"] = True
        seg["decision_humaine"] = "modifier"

    source = right if direction == "right_to_left" else left
    destination = left if direction == "right_to_left" else right
    record = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "type_operation": "reattribution_manuelle_frontiere",
        "direction": direction,
        "fragment": fragment.strip(),
        "segment_gauche_id": left.get("id"),
        "segment_droite_id": right.get("id"),
        "locuteur_source": source.get("locuteur") or source.get("locuteur_original"),
        "locuteur_destination": destination.get("locuteur") or destination.get("locuteur_original"),
        "texte_gauche_avant": left_before,
        "texte_gauche_apres": left_after,
        "texte_droite_avant": right_before,
        "texte_droite_apres": right_after,
        "timecodes_modifies": False,
        "frontiere_temporelle_a_verifier": True,
        "validation_humaine": True,
    }
    document.setdefault("operations_manuelles", []).append(record)
    append_human_validation(document, record)
    clear_text_widget_state(left, left_index)
    clear_text_widget_state(right, right_index)
    update_indices(document)
    return left_index if direction == "right_to_left" else right_index


def render_manual_boundary_repair(
    document: dict[str, Any],
    left_index: int,
    right_index: int,
    selected_index: int,
    title: str,
) -> None:
    """Affiche une réparation contrôlée pour une frontière entre deux locuteurs."""
    segments = document.get("segments", [])
    if left_index < 0 or right_index >= len(segments) or right_index != left_index + 1:
        return
    left = segments[left_index]
    right = segments[right_index]
    left_loc = left.get("locuteur") or left.get("locuteur_original", "?")
    right_loc = right.get("locuteur") or right.get("locuteur_original", "?")
    if left_loc == right_loc:
        return

    left_text = current_segment_text(left)
    right_text = current_segment_text(right)
    reasons = boundary_suspicion_reasons(
        left_text,
        right_text,
        left.get("end"),
        right.get("start"),
    )
    signature = hashlib.sha1(
        f"{left_index}|{right_index}|{left_text}|{right_text}".encode("utf-8")
    ).hexdigest()[:10]

    with st.expander(
        f"{title} · {locuteur_option_label(document, str(left_loc))} → {locuteur_option_label(document, str(right_loc))}",
        expanded=bool(reasons),
    ):
        if reasons:
            st.warning("Frontière potentiellement incohérente : " + " ; ".join(reasons) + ".")
        else:
            st.caption("Aucun indice automatique fort, mais la frontière peut être corrigée manuellement après écoute.")
        st.caption("Aucun mot n'est déplacé automatiquement. Les timecodes restent inchangés et seront signalés comme à vérifier.")

        preview_left, preview_right = st.columns(2)
        with preview_left:
            st.markdown(f"**Passage de gauche — {locuteur_option_label(document, str(left_loc))}**")
            st.code(clean_text_preview(left_text, 520), language="text")
        with preview_right:
            st.markdown(f"**Passage de droite — {locuteur_option_label(document, str(right_loc))}**")
            st.code(clean_text_preview(right_text, 520), language="text")

        direction = st.radio(
            "Déplacement",
            ["right_to_left", "left_to_right"],
            format_func=lambda value: (
                "Déplacer le début du passage de droite vers le passage de gauche"
                if value == "right_to_left"
                else "Déplacer la fin du passage de gauche vers le passage de droite"
            ),
            key=f"boundary_direction_{left_index}_{right_index}_{signature}",
        )
        default_fragment = (
            suggest_leading_boundary_fragment(right_text)
            if direction == "right_to_left"
            else suggest_trailing_boundary_fragment(left_text)
        )
        fragment = st.text_area(
            "Fragment exact à déplacer",
            value=default_fragment,
            height=90,
            help="Le fragment peut être raccourci, mais il doit rester exactement au début ou à la fin du passage source.",
            key=f"boundary_fragment_{direction}_{left_index}_{right_index}_{signature}",
        )

        valid_preview = False
        try:
            left_after, right_after = transfer_boundary_fragment(
                left_text,
                right_text,
                direction,
                fragment,
            )
            valid_preview = True
            st.markdown("**Aperçu après déplacement**")
            after_left, after_right = st.columns(2)
            with after_left:
                st.code(clean_text_preview(left_after, 520), language="text")
            with after_right:
                st.code(clean_text_preview(right_after, 520), language="text")
        except ValueError as exc:
            st.info(str(exc))

        confirmed = st.checkbox(
            "Je confirme ce déplacement de texte entre les deux locuteurs.",
            key=f"boundary_confirm_{direction}_{left_index}_{right_index}_{signature}",
        )
        if st.button(
            "Appliquer le déplacement",
            type="primary",
            use_container_width=True,
            disabled=not valid_preview or not confirmed,
            key=f"boundary_apply_{direction}_{left_index}_{right_index}_{signature}",
        ):
            new_index = apply_manual_boundary_move(
                document,
                left_index,
                right_index,
                direction,
                fragment,
            )
            st.session_state["selected_segment_index"] = new_index
            st.success("Fragment déplacé et enregistré dans les validations du document courant.")
            st.rerun()


tabs = st.tabs(["Traitement automatique", "Éditeur / validation", "Locuteurs", "Glossaire local", "Mémoire locale", "Aide"])

with tabs[0]:
    st.header("Traitement automatique")
    st.write("Chargez une transcription Markdown, lancez le traitement automatique, puis téléchargez les résultats. L'éditeur reste facultatif.")
    if not settings.ilaas_api_key:
        st.warning("Aucune clé ILaaS détectée dans le fichier .env. Le traitement avec ILaaS ne pourra pas démarrer.")
    uploaded = st.file_uploader("Transcription Markdown", type=["md"], key="auto_upload")
    if uploaded and st.button("Lancer le traitement automatique", type="primary", key="run_auto_processing"):
        md_text = uploaded.read().decode("utf-8")
        progress_bar = st.progress(0.0)
        status = st.empty()
        def progress(i: int, total: int, segment: dict[str, Any]) -> None:
            progress_bar.progress(i / total)
            status.write(f"{i}/{total} — {segment.get('start')} → {segment.get('end')} | {segment.get('locuteur')}")
        try:
            document = process_document(
                markdown_text=md_text,
                source_name=uploaded.name,
                use_llm=True,
                model_correction=MODEL_CORRECTION,
                model_enrichissement=MODEL_ENRICHISSEMENT,
                llm_correction_mode=DEFAULT_LLM_CORRECTION_MODE,
                enrichissement_mode=DEFAULT_ENRICHISSEMENT_MODE,
                max_segments=None,
                progress_callback=progress,
            )
            update_indices(document)
            human_validation_records(document)
            clear_editor_widget_states()
            st.session_state["auto_document"] = document
            st.session_state["auto_prefix"] = safe_prefix(uploaded.name)
            st.session_state["edit_document"] = document
            st.session_state["selected_segment_index"] = 0
            st.success("Traitement terminé. Les fichiers restent disponibles ci-dessous même après changement d'onglet.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Erreur pendant le traitement : {exc}")
    auto_doc = st.session_state.get("auto_document")
    if auto_doc:
        st.subheader("Fichiers générés")
        make_downloads(auto_doc, prefix=st.session_state.get("auto_prefix", "transcription"), key_prefix="auto_downloads")
        with st.expander("Aperçu du Markdown final", expanded=True):
            st.text_area("Aperçu", export_readable_markdown(auto_doc)[:20000], height=500)

with tabs[1]:
    st.header("Éditeur et validation humaine")
    st.write("Le texte complet est affiché à gauche. Sélectionnez un passage pour modifier le texte, le locuteur ou les annotations.")
    st.info("Pour reprendre une édition complète avec la comparaison avant/après, chargez de préférence le fichier processed.json. Le Markdown reste lisible et modifiable, mais il ne contient pas l'historique des corrections.")
    upload_edit = st.file_uploader("Charger un processed.json (recommandé) ou un Markdown", type=["json", "md"], key="edit_upload")
    if upload_edit:
        # Un UploadedFile reste présent dans le widget pendant les reruns. Sans ce
        # contrôle, le document était réimporté à chaque clic et la sélection était
        # remise à 0, ce qui expliquait à la fois le retour au premier passage et le
        # fort effet de rafraîchissement.
        upload_bytes = upload_edit.getvalue()
        upload_signature = (
            f"{upload_edit.name}:{len(upload_bytes)}:"
            f"{hashlib.sha256(upload_bytes).hexdigest()}"
        )
        if st.session_state.get("edit_upload_signature") != upload_signature:
            try:
                clear_editor_widget_states()
                st.session_state["edit_document"] = document_from_upload(upload_edit)
                update_indices(st.session_state["edit_document"])
                st.session_state["selected_segment_index"] = 0
                st.session_state["edit_upload_signature"] = upload_signature
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
    doc = current_doc_for_editor()
    if doc:
        update_indices(doc)
        segments = doc.get("segments", [])
        if segments:
            locuteurs = all_locuteurs(doc)
            locuteur_filter_options = ["Tous"] + locuteurs
            statut_filter_options = ["Tous"] + list(ETATS_TEXTE)
            acte_filter_options = ["Tous"] + list(ACTES)
            if st.session_state.get("filter_locuteur") not in locuteur_filter_options:
                st.session_state["filter_locuteur"] = "Tous"
            if st.session_state.get("filter_statut") not in statut_filter_options:
                st.session_state["filter_statut"] = "Tous"
            if st.session_state.get("filter_acte") not in acte_filter_options:
                st.session_state["filter_acte"] = "Tous"
            st.session_state.setdefault("filter_search", "")
            filtre_locuteur = st.session_state.get("filter_locuteur", "Tous")
            filtre_statut = st.session_state.get("filter_statut", "Tous")
            filtre_acte = st.session_state.get("filter_acte", "Tous")
            recherche = st.session_state.get("filter_search", "")
            filtered_indices = []
            for i, seg in enumerate(segments):
                enrich = seg.get("enrichissement") or {}
                locuteur = seg.get("locuteur") or seg.get("locuteur_original")
                statut = text_state_for_filter(seg)
                acte = enrich.get("acte_dialogue", "incertain")
                text = seg.get("texte_final") or seg.get("texte_corrige_auto") or seg.get("texte_original") or ""
                if filtre_locuteur != "Tous" and locuteur != filtre_locuteur:
                    continue
                if filtre_statut != "Tous" and statut != filtre_statut:
                    continue
                if filtre_acte != "Tous" and acte != filtre_acte:
                    continue
                if recherche and recherche.lower() not in text.lower():
                    continue
                filtered_indices.append(i)
            selected_index = min(st.session_state.get("selected_segment_index", 0), len(segments) - 1)
            if filtered_indices and selected_index not in filtered_indices:
                selected_index = filtered_indices[0]
            st.session_state["selected_segment_index"] = selected_index
            col_left, col_right = st.columns([1.23, 1], gap="large")
            with col_left:
                st.subheader("Transcription complète")
                st.caption(f"{len(filtered_indices)} passage(s) affiché(s). Cliquez sur un passage pour l'éditer à droite.")
                with st.container(height=820, border=True):
                    st.markdown('<span class="transcription-list-marker"></span>', unsafe_allow_html=True)
                    if not filtered_indices:
                        st.warning("Aucun passage ne correspond aux filtres ou à la recherche.")
                    for i in filtered_indices:
                        seg = segments[i]
                        label = segment_button_label(doc, seg, i)
                        st.button(
                            label,
                            key=f"select_segment_{i}",
                            use_container_width=True,
                            type="primary" if i == selected_index else "secondary",
                            on_click=select_segment,
                            args=(i,),
                        )
                    # Relire la valeur éventuellement mise à jour par un callback, afin que
                    # le panneau droit et la coloration de la liste restent cohérents.
                    selected_index = min(st.session_state.get("selected_segment_index", selected_index), len(segments) - 1)
            with col_right:
                segment = segments[selected_index]
                ensure_text_version_fields(segment)
                enrich = normalise_enrichissement(segment)
                locuteurs_now = all_locuteurs(doc)
                editor_keys = initialise_editor_text_state(segment, selected_index)
                st.subheader("Passage sélectionné")
                st.markdown(f"**Segment {selected_index + 1}** · {segment.get('start')} → {segment.get('end')} · {locuteur_option_label(doc, segment.get('locuteur') or segment.get('locuteur_original', '?'))}")
                texte_tab, annotations_tab, decoupage_tab, navigation_tab = st.tabs(["Texte et correction", "Annotations", "Découpage/fusion", "Navigation / filtres"])

                with texte_tab:
                    title_col, toggle_col = st.columns([1.65, 1.35])
                    title_col.markdown("**Différence original → version actuelle**")
                    with toggle_col:
                        st.markdown(
                            '<span class="current-version-toggle-marker"></span>',
                            unsafe_allow_html=True,
                        )
                        st.toggle(
                            "Utiliser la version actuelle",
                            key=editor_keys["toggle"],
                            on_change=switch_editor_text_source,
                            args=(str(segment.get("id")), selected_index),
                        )
                    st.markdown(
                        "<div class='diff-box'>"
                        + diff_html(segment.get("texte_original", ""), segment.get("texte_final", ""))
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                    st.text_area(
                        "Version corrigée / modifiée",
                        height=adaptive_text_area_height(
                            str(st.session_state.get(editor_keys["text"], ""))
                        ),
                        key=editor_keys["text"],
                    )
                    if segment.get("corrections"):
                        with st.expander("Corrections candidates détaillées", expanded=False):
                            st.dataframe(pd.DataFrame(segment.get("corrections", [])), use_container_width=True, hide_index=True)
                    text_notice_key = f"save_text_notice_{segment.get('id')}_{selected_index}"
                    st.button(
                        "Enregistrer",
                        type="primary",
                        use_container_width=True,
                        key=f"save_text_{segment.get('id')}_{selected_index}",
                        on_click=save_editor_segment,
                        args=(str(segment.get("id")), selected_index, text_notice_key),
                    )
                    if st.session_state.pop(text_notice_key, False):
                        st.success("Modifications enregistrées.")

                with annotations_tab:
                    current_loc = segment.get("locuteur") or segment.get("locuteur_original") or locuteurs_now[0]
                    loc_index = locuteurs_now.index(current_loc) if current_loc in locuteurs_now else 0
                    st.selectbox(
                        "Locuteur validé",
                        locuteurs_now,
                        index=loc_index,
                        format_func=lambda x: locuteur_option_label(doc, x),
                        key=f"loc_{segment.get('id')}_{selected_index}",
                    )
                    acte_initial = enrich.get("acte_dialogue", "incertain")
                    st.selectbox(
                        "Acte de dialogue",
                        list(ACTES),
                        index=list(ACTES).index(acte_initial) if acte_initial in ACTES else list(ACTES).index("incertain"),
                        format_func=lambda x: ACTES[x],
                        key=f"acte_{segment.get('id')}_{selected_index}",
                    )
                    previous_ids = [None] + [s.get("id") for s in segments[:selected_index] if s.get("id")]
                    current_repond = enrich.get("repond_a") if enrich.get("repond_a") in previous_ids else None
                    st.selectbox(
                        "Répond à",
                        previous_ids,
                        index=previous_ids.index(current_repond),
                        format_func=lambda x: format_repond_option(x, doc),
                        key=f"repond_{segment.get('id')}_{selected_index}",
                    )
                    st.text_input(
                        "Thème",
                        value=str(enrich.get("theme") or ""),
                        key=f"theme_{segment.get('id')}_{selected_index}",
                    )
                    st.checkbox(
                        "Rupture thématique avant ce passage",
                        value=bool(enrich.get("rupture_thematique_avant")),
                        key=f"rupture_{segment.get('id')}_{selected_index}",
                    )
                    second = enrich.get("second_degre") or {}
                    second_label = second.get("label", "non_detecte") if isinstance(second, dict) else "non_detecte"
                    st.selectbox(
                        "Second degré",
                        list(SECOND_DEGRE),
                        index=list(SECOND_DEGRE).index(second_label) if second_label in SECOND_DEGRE else 0,
                        format_func=lambda x: SECOND_DEGRE[x],
                        key=f"second_{segment.get('id')}_{selected_index}",
                    )
                    annotations_notice_key = f"save_annotations_notice_{segment.get('id')}_{selected_index}"
                    st.button(
                        "Enregistrer",
                        type="primary",
                        use_container_width=True,
                        key=f"save_annotations_{segment.get('id')}_{selected_index}",
                        on_click=save_editor_segment,
                        args=(str(segment.get("id")), selected_index, annotations_notice_key),
                    )
                    if st.session_state.pop(annotations_notice_key, False):
                        st.success("Modifications enregistrées.")

                with decoupage_tab:
                    st.markdown("**Réparer manuellement une frontière de locuteur**")
                    render_manual_boundary_repair(
                        doc,
                        selected_index - 1,
                        selected_index,
                        selected_index,
                        "Frontière précédente",
                    )
                    render_manual_boundary_repair(
                        doc,
                        selected_index,
                        selected_index + 1,
                        selected_index,
                        "Frontière suivante",
                    )

                    st.markdown("**Fusion simple**")
                    f_prev, f_next = st.columns(2)
                    if f_prev.button("Fusionner avec le précédent", disabled=selected_index <= 0, use_container_width=True, key=f"merge_prev_{segment.get('id')}_{selected_index}"):
                        new_index = merge_segments_in_document(doc, selected_index - 1, selected_index)
                        st.session_state["selected_segment_index"] = new_index
                        st.success("Segments fusionnés.")
                        st.rerun()
                    if f_next.button("Fusionner avec le suivant", disabled=selected_index >= len(segments) - 1, use_container_width=True, key=f"merge_next_{segment.get('id')}_{selected_index}"):
                        new_index = merge_segments_in_document(doc, selected_index, selected_index + 1)
                        st.session_state["selected_segment_index"] = new_index
                        st.success("Segments fusionnés.")
                        st.rerun()

                    st.markdown("**Découper ce segment**")
                    st.text_area(
                        "Partie 1",
                        height=adaptive_text_area_height(
                            str(st.session_state.get(editor_keys["split_part1"], ""))
                        ),
                        key=editor_keys["split_part1"],
                    )
                    st.text_area(
                        "Partie 2",
                        height=adaptive_text_area_height(
                            str(st.session_state.get(editor_keys["split_part2"], ""))
                        ),
                        key=editor_keys["split_part2"],
                    )
                    split_part1 = str(st.session_state.get(editor_keys["split_part1"], ""))
                    split_part2 = str(st.session_state.get(editor_keys["split_part2"], ""))
                    c_loc1, c_loc2 = st.columns(2)
                    split_loc1 = c_loc1.selectbox("Locuteur partie 1", locuteurs_now, index=loc_index, format_func=lambda x: locuteur_option_label(doc, x), key=f"split_loc1_{segment.get('id')}_{selected_index}")
                    split_loc2 = c_loc2.selectbox("Locuteur partie 2", locuteurs_now, index=loc_index, format_func=lambda x: locuteur_option_label(doc, x), key=f"split_loc2_{segment.get('id')}_{selected_index}")
                    if st.button("Appliquer le découpage", disabled=not split_part1.strip() or not split_part2.strip(), use_container_width=True, key=f"apply_split_{segment.get('id')}_{selected_index}"):
                        split_segment_in_document(
                            doc,
                            selected_index,
                            split_part1,
                            split_part2,
                            split_loc1,
                            split_loc2,
                            use_current=bool(
                                st.session_state.get(editor_keys["toggle"], True)
                            ),
                        )
                        st.session_state["selected_segment_index"] = selected_index
                        st.success("Segment découpé. Les timecodes sont estimés proportionnellement au texte.")
                        st.rerun()

                with navigation_tab:
                    st.markdown("**Navigation / filtres**")
                    f1, f2, f3, f4 = st.columns([1, 1, 1, 1.35])
                    f1.selectbox("Locuteur", locuteur_filter_options, key="filter_locuteur", format_func=lambda x: x if x == "Tous" else locuteur_option_label(doc, x))
                    f2.selectbox("État du texte", statut_filter_options, format_func=lambda x: x if x == "Tous" else ETATS_TEXTE[x], key="filter_statut")
                    f3.selectbox("Acte", acte_filter_options, format_func=lambda x: x if x == "Tous" else ACTES[x], key="filter_acte")
                    f4.text_input("Rechercher", key="filter_search")
                    st.caption(f"{len(filtered_indices)} passage(s) affiché(s) sur {len(segments)}.")
                    st.button(
                        "Réinitialiser les filtres",
                        use_container_width=False,
                        key="reset_filters_navigation",
                        on_click=reset_navigation_filters,
                    )

            st.subheader("Exports après édition")
            make_downloads(doc, prefix="transcription_editee", key_prefix="edit_downloads")

with tabs[2]:
    st.header("Gestion des locuteurs")
    doc = current_doc_for_editor()
    if not doc:
        st.info("Chargez ou traitez d'abord une transcription pour modifier les noms de locuteurs.")
    else:
        update_indices(doc)
        aliases = doc.setdefault("locuteur_aliases", {})
        rows = [{"locuteur": loc, "nom_affiche": aliases.get(loc, "")} for loc in all_locuteurs(doc)]
        edited = st.data_editor(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
            disabled=["locuteur"],
            column_config={
                "locuteur": st.column_config.TextColumn("Code"),
                "nom_affiche": st.column_config.TextColumn("Nom / rôle / pseudonyme"),
            },
            key="locuteurs_editor",
        )
        c1, c2 = st.columns([1, 2])
        if c1.button("Enregistrer les noms", type="primary", use_container_width=True, key="save_speaker_names"):
            doc["locuteur_aliases"] = {str(r["locuteur"]): str(r.get("nom_affiche", "")).strip() for _, r in edited.iterrows() if str(r.get("nom_affiche", "")).strip()}
            st.success("Noms de locuteurs enregistrés pour les exports et l'éditeur.")
            st.rerun()
        c2.info("Exemple : L1 → Animateur, L2 → Chercheur, L3 → Parent. Les codes L1/L2 restent conservés pour la traçabilité.")

with tabs[3]:
    st.header("Glossaire local")
    st.write("Le glossaire contient les formes validées des entités, acronymes, lieux et termes spécialisés.")
    entries = load_glossary(GLOSSARY_PATH)

    st.subheader("Entrées")
    df = pd.DataFrame(flatten_for_simple_table(entries))
    edited = st.data_editor(
        df,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_order=["Supprimer", "forme_validee", "abreviation", "type", "commentaire", "utiliser"],
        column_config={
            "Supprimer": st.column_config.CheckboxColumn("Supprimer"),
            "forme_validee": st.column_config.TextColumn("Forme validée", required=False),
            "abreviation": st.column_config.TextColumn("Abréviation", required=False),
            "type": st.column_config.TextColumn("Type", required=False),
            "commentaire": st.column_config.TextColumn("Commentaire", required=False),
            "utiliser": st.column_config.CheckboxColumn("Utiliser", default=True),
            "id": None,
            "variantes": None,
        },
        key="glossary_editor",
    )
    rows_glossaire = edited.to_dict(orient="records")
    nb_a_supprimer = sum(1 for row in rows_glossaire if bool(row.get("Supprimer", False)))
    col_save, col_delete, col_download = st.columns([1, 1.25, 1])
    if col_save.button("Sauvegarder le glossaire", type="primary", use_container_width=True, key="save_glossary_button"):
        save_glossary(unflatten_from_simple_table(rows_glossaire, entries), GLOSSARY_PATH)
        st.success("Glossaire sauvegardé.")
        st.rerun()
    if col_delete.button("Supprimer les lignes cochées", disabled=nb_a_supprimer == 0, use_container_width=True, key="delete_checked_glossary_button"):
        st.session_state["confirm_delete_glossary"] = True
    col_download.download_button(
        "Télécharger JSON",
        json.dumps(unflatten_from_simple_table(rows_glossaire, entries), ensure_ascii=False, indent=2),
        "glossaire.json",
        "application/json",
        key="download_glossary",
        use_container_width=True,
    )
    if st.session_state.get("confirm_delete_glossary"):
        def delete_glossary_rows():
            save_glossary(unflatten_from_simple_table(rows_glossaire, entries), GLOSSARY_PATH)
        confirm_dialog("Confirmer la suppression", f"Vous allez supprimer {nb_a_supprimer} entrée(s) du glossaire.", "Confirmer", "confirm_delete_glossary", delete_glossary_rows)

with tabs[4]:
    st.header("Mémoire locale de correction")
    records = load_memory(MEMORY_PATH)
    if not records:
        st.info("Mémoire vide.")
    else:
        col_f1, col_f2 = st.columns([2, 1])
        search_mem = col_f1.text_input("Rechercher dans la mémoire", key="memory_search")
        type_values = sorted({str(r.get("type", "")) for r in records if r.get("type")})
        type_filter = col_f2.selectbox("Type", ["Tous"] + type_values, key="memory_type")
        filtered = []
        for r in records:
            text_blob = json.dumps(r, ensure_ascii=False).lower()
            if search_mem and search_mem.lower() not in text_blob:
                continue
            if type_filter != "Tous" and r.get("type") != type_filter:
                continue
            filtered.append(r)
        st.caption(f"{len(filtered)} entrée(s) affichée(s) sur {len(records)}.")
        edited_mem = st.data_editor(
            pd.DataFrame(memory_rows(filtered)),
            use_container_width=True,
            hide_index=True,
            disabled=["id", "type", "avant", "apres", "occurrences", "derniere"],
            column_config={
                "Supprimer": st.column_config.CheckboxColumn("Supprimer"),
                "actif": st.column_config.CheckboxColumn("Utiliser"),
                "type": st.column_config.TextColumn("Type"),
                "avant": st.column_config.TextColumn("Avant"),
                "apres": st.column_config.TextColumn("Après / décision"),
                "occurrences": st.column_config.NumberColumn("Occ."),
                "derniere": st.column_config.TextColumn("Dernière occurrence"),
                "id": None,
            },
            key="memory_editor",
        )
        edited_rows_mem = edited_mem.to_dict(orient="records")
        selected_memory_ids = {str(row.get("id")) for row in edited_rows_mem if bool(row.get("Supprimer", False)) and row.get("id")}
        mem_cols = st.columns([1.1, 1.25, 1, 0.9])
        if mem_cols[0].button("Sauvegarder", type="primary", use_container_width=True, key="save_memory_button"):
            filtered_updated = apply_memory_editor_rows(filtered, edited_rows_mem)
            filtered_ids = {r.get("id") for r in filtered}
            new_records = [r for r in records if r.get("id") not in filtered_ids] + filtered_updated
            save_memory(MEMORY_PATH, new_records)
            st.success("Mémoire sauvegardée.")
            st.rerun()
        if mem_cols[1].button("Supprimer les lignes cochées", disabled=not selected_memory_ids, use_container_width=True, key="delete_checked_memory_button"):
            st.session_state["confirm_delete_memory_selected"] = True
        text = "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
        mem_cols[2].download_button("Télécharger JSONL", text + ("\n" if text else ""), "correction_memory.jsonl", "application/jsonl", key="download_memory", use_container_width=True)
        if mem_cols[3].button("Vider", use_container_width=True, key="clear_memory_button"):
            st.session_state["confirm_clear_memory"] = True
        if st.session_state.get("confirm_delete_memory_selected"):
            def delete_selected_memory():
                save_memory(MEMORY_PATH, [r for r in records if str(r.get("id")) not in selected_memory_ids])
            confirm_dialog("Supprimer les entrées sélectionnées", f"Vous allez supprimer {len(selected_memory_ids)} entrée(s) de la mémoire locale.", "Supprimer", "confirm_delete_memory_selected", delete_selected_memory)
        if st.session_state.get("confirm_clear_memory"):
            def clear_memory():
                save_memory(MEMORY_PATH, [])
            confirm_dialog("Vider la mémoire", "Toutes les entrées de mémoire locale seront supprimées.", "Vider", "confirm_clear_memory", clear_memory)
        with st.expander("Voir les détails techniques JSON", expanded=False):
            st.json(records)

with tabs[5]:
    st.header("Aide")
    st.markdown(
        f"""
### 1. Traiter automatiquement une transcription

1. Ouvrir **Traitement automatique**.
2. Charger un fichier Markdown produit en amont.
3. Cliquer sur **Lancer le traitement automatique**.
4. Télécharger les fichiers générés ou continuer dans **Éditeur / validation**.

Le même traitement peut aussi être lancé par script sur le cloud lorsqu'un fichier est déposé dans un dossier surveillé.

### 2. Valider dans l'éditeur

Pour reprendre une édition complète, charger de préférence le fichier `processed.json`. Le Markdown ne contient pas l'historique nécessaire à la comparaison avant/après.

1. Choisir un passage dans la colonne de gauche.
2. Activer **Utiliser la version actuelle** pour travailler sur la correction automatique, ou le désactiver pour afficher l'original.
3. Modifier le texte, le locuteur ou les annotations si nécessaire.
4. Cliquer sur **Enregistrer** dans **Texte et correction** ou **Annotations**.

Le diff et les champs de **Découpage/fusion** sont resynchronisés après l'enregistrement.

### 3. Modifier les noms de locuteurs

Ouvrir **Locuteurs**, puis associer un code comme `L1` ou `L2` à un nom, rôle ou pseudonyme. Les codes sont conservés pour la traçabilité.

### 4. Gérer le glossaire

Le glossaire sert à corriger les termes spécialisés et les acronymes. Vous pouvez ajouter une entrée, modifier une entrée existante, la désactiver ou la supprimer après confirmation.

### 5. Gérer la mémoire locale

Le journal humain du document courant enregistre ses décisions. La mémoire locale ne garde que les corrections réutilisables. Vous pouvez rechercher, désactiver, supprimer ou vider cette mémoire.

### 6. Exports

- **Markdown final** : version lisible.
- **HTML surligné** : corrections visibles.
- **Segments CSV** : tableau simplifié pour l’analyse.
- **JSON complet** : toutes les traces techniques.
- **Corrections auto JSONL** : propositions automatiques.
- **Validations humaines JSONL** : décisions humaines du document courant.
- **Télécharger tous les fichiers (.zip)** : archive regroupant les exports disponibles.

### 7. Modèles utilisés

- Correction textuelle : `{MODEL_CORRECTION}`.
- Enrichissement discursif : `{MODEL_ENRICHISSEMENT}`.

        """
    )
