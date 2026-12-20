"""Automatic processing pipeline."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .config import load_settings
from .glossary import apply_deterministic_glossary, find_relevant_entries, load_glossary, protect_valid_abbreviations
from .guards import guard_or_fallback
from .ilaas_client import IlaasClient
from .memory import find_relevant_memory, load_memory
from .parser import parse_markdown_transcript
from .segment_utils import normalise_segments_before_processing, smooth_themes
from .prompts import (
    CORRECTION_SYSTEM_PROMPT,
    ENRICHMENT_SYSTEM_PROMPT,
    build_correction_user_prompt,
    build_enrichment_user_prompt,
)

DEFAULT_MODELS = {
    "correction": "qwen-3.6-35b-instruct",
    "enrichissement": "gemma-4-31b",
}

ProgressCallback = Callable[[int, int, dict[str, Any]], None]


def rule_enrichment(segment: dict[str, Any], previous_text_segment: dict[str, Any] | None) -> dict[str, Any]:
    text = segment.get("texte_corrige_auto") or segment.get("texte_original") or ""
    lower = text.lower()

    if segment.get("is_warning_segment"):
        return {
            "tour_de_parole_regle": "nouveau_tour",
            "acte_dialogue": "incertain",
            "repond_a": None,
            "theme": "incertain",
            "rupture_thematique_avant": False,
            "second_degre": {"label": "incertain", "indices": []},
            "alerte_diarisation": {
                "alerte_discursive": True,
                "type_alerte": "segment_non_fiable",
                "changement_locuteur_interne": "incertain",
                "decoupage_recommande": False,
                "position_approximative": None,
                "segments_proposes": [],
                "a_verifier_audio": True,
                "justification_courte": "Segment signalé comme probablement halluciné ou non fiable.",
            },
            "justification_courte": "Segment non fiable, vérification audio recommandée.",
        }

    if "?" in text or lower.strip().startswith(("pourquoi", "comment", "est-ce que", "quand", "où", "qui")):
        acte = "question"
    elif lower.strip() in {"d'accord", "d'accord.", "oui", "oui.", "exactement", "exactement."}:
        acte = "acquiescement"
    else:
        acte = "affirmation"

    second_label = "non_detecte"
    second_indices: list[str] = []
    if "〔rire〕" in text or "rire" in lower:
        if any(expr in lower for expr in ["tout le monde adore", "bien sûr", "grand classique"]):
            second_label = "probable"
            second_indices = ["rire", "contraste possible"]
        else:
            second_label = "possible"
            second_indices = ["rire"]

    alert_type = "aucune"
    internal_change = "non"
    verify_audio = False
    split = False
    if "〔chevauchement parole possible〕" in text or "chevauchement parole possible" in lower:
        alert_type = "chevauchement_possible"
        internal_change = "incertain"
        verify_audio = True
    elif "?" in text and any(token in lower for token in [" oui", " non", " bah", " enfin"]):
        alert_type = "changement_locuteur_interne"
        internal_change = "possible"
        verify_audio = True
        split = True

    tour = "nouveau_tour"
    if previous_text_segment and previous_text_segment.get("locuteur") == segment.get("locuteur"):
        tour = "continuation_meme_locuteur"

    return {
        "tour_de_parole_regle": tour,
        "acte_dialogue": acte,
        "repond_a": None,
        "theme": "incertain",
        "rupture_thematique_avant": False,
        "second_degre": {"label": second_label, "indices": second_indices},
        "alerte_diarisation": {
            "alerte_discursive": alert_type != "aucune",
            "type_alerte": alert_type,
            "changement_locuteur_interne": internal_change,
            "decoupage_recommande": split,
            "position_approximative": None,
            "segments_proposes": [],
            "a_verifier_audio": verify_audio,
            "justification_courte": "Annotation produite par règles simples, à valider.",
        },
        "justification_courte": "Règles locales sans LLM.",
    }


def make_client(use_llm: bool) -> IlaasClient | None:
    if not use_llm:
        return None
    settings = load_settings()
    return IlaasClient(api_key=settings.ilaas_api_key or "", base_url=settings.ilaas_base_url)


def process_document(
    markdown_text: str,
    source_name: str = "",
    glossary_path: str | Path = "data/glossaire.json",
    memory_path: str | Path = "data/correction_memory.jsonl",
    use_llm: bool = False,
    model_correction: str = DEFAULT_MODELS["correction"],
    model_enrichissement: str = DEFAULT_MODELS["enrichissement"],
    llm_correction_mode: str = "relevant_only",
    enrichissement_mode: str = "all",
    max_segments: int | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    preamble, parsed_segments = parse_markdown_transcript(markdown_text)
    original_segment_count = len(parsed_segments)
    raw_segments = [segment.to_dict() for segment in parsed_segments]
    raw_segments = normalise_segments_before_processing(raw_segments)
    if max_segments is not None:
        raw_segments = raw_segments[:max_segments]

    glossary_entries = load_glossary(glossary_path)
    memory_records = load_memory(memory_path)
    client = make_client(use_llm)

    processed: list[dict[str, Any]] = []
    previous_text_segment: dict[str, Any] | None = None
    total = len(raw_segments)

    for i, segment in enumerate(raw_segments, start=1):
        if progress_callback:
            progress_callback(i, total, segment)

        original = segment["texte"]
        out = {
            **segment,
            "locuteur_original": segment.get("locuteur"),
            "texte_original": original,
            "texte_corrige_auto": original,
            "texte_version_actuelle": original,
            "utiliser_version_actuelle": True,
            "texte_final": original,
            "corrections": [],
            "llm_traces": {},
            "guard_warnings": [],
            "decision_humaine": "non_revu",
            "commentaire_humain": "",
            "enrichissement": {},
        }

        if segment.get("is_info"):
            out["enrichissement"] = {}
            processed.append(out)
            continue

        if segment.get("is_warning_segment"):
            out["guard_warnings"].append("segment_probablement_non_fiable")
            out["enrichissement"] = rule_enrichment(out, previous_text_segment)
            processed.append(out)
            previous_text_segment = out
            continue

        relevant_glossary = find_relevant_entries(original, glossary_entries)
        relevant_memory = find_relevant_memory(original, memory_records)

        deterministic_text, deterministic_corrections = apply_deterministic_glossary(original, relevant_glossary)
        if deterministic_text != original:
            out["texte_corrige_auto"] = deterministic_text
            out["texte_version_actuelle"] = deterministic_text
            out["texte_final"] = deterministic_text
            out["corrections"].extend(deterministic_corrections)

        should_call_correction = (
            client is not None
            and llm_correction_mode != "none"
            and (
                llm_correction_mode == "all"
                or bool(relevant_glossary)
                or bool(relevant_memory)
            )
        )

        if should_call_correction:
            prompt = build_correction_user_prompt(original, relevant_glossary, relevant_memory)
            try:
                result = client.chat_json(
                    model=model_correction,
                    system_prompt=CORRECTION_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    max_tokens=500,
                )
                parsed = result.get("parsed") or {}
                proposed = parsed.get("texte_corrige", original)
                final_text, reasons, fallback = guard_or_fallback(
                    original, proposed, parsed.get("modification_necessaire")
                )
                final_text, abbreviation_reasons = protect_valid_abbreviations(
                    original, final_text, relevant_glossary
                )
                if abbreviation_reasons:
                    reasons.extend(abbreviation_reasons)
                out["llm_traces"]["correction"] = {
                    "model": model_correction,
                    "json_valid": result.get("json_valid"),
                    "elapsed_seconds": round(result.get("elapsed_seconds", 0), 3),
                    "usage": result.get("usage"),
                    "fallback": fallback,
                    "guard_reasons": reasons,
                }
                if final_text != original:
                    out["texte_corrige_auto"] = final_text
                    out["texte_version_actuelle"] = final_text
                    out["texte_final"] = final_text
                    out["corrections"].append(
                        {
                            "type": parsed.get("type_correction", "llm"),
                            "avant": original,
                            "apres": final_text,
                            "source": f"ILaaS:{model_correction}",
                            "statut": "proposition_auto",
                            "justification": parsed.get("justification_courte", ""),
                        }
                    )
                elif fallback and proposed != original:
                    out["guard_warnings"].extend(reasons)
                    out["corrections"].append(
                        {
                            "type": "proposition_rejetee_par_garde_fou",
                            "avant": original,
                            "apres": proposed,
                            "source": f"ILaaS:{model_correction}",
                            "statut": "a_verifier",
                            "justification": "; ".join(reasons),
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                out["guard_warnings"].append(f"erreur_correction_llm:{exc}")

        processed.append(out)

        should_enrich = client is not None and enrichissement_mode != "none"
        if should_enrich:
            context_segments = processed + [
                {
                    **future,
                    "texte_original": future["texte"],
                    "texte_corrige_auto": future["texte"],
                    "texte_version_actuelle": future["texte"],
                    "utiliser_version_actuelle": True,
                    "texte_final": future["texte"],
                }
                for future in raw_segments[len(processed):]
            ]
            try:
                result = client.chat_json(
                    model=model_enrichissement,
                    system_prompt=ENRICHMENT_SYSTEM_PROMPT,
                    user_prompt=build_enrichment_user_prompt(context_segments, segment["index"]),
                    max_tokens=900,
                )
                parsed = result.get("parsed") or {}
                if not result.get("json_valid"):
                    parsed = rule_enrichment(out, previous_text_segment)
                    out["guard_warnings"].append("enrichissement_json_invalide_fallback_regles")
                parsed.setdefault(
                    "tour_de_parole_regle",
                    "continuation_meme_locuteur"
                    if previous_text_segment and previous_text_segment.get("locuteur") == out.get("locuteur")
                    else "nouveau_tour",
                )
                out["enrichissement"] = parsed
                out["llm_traces"]["enrichissement"] = {
                    "model": model_enrichissement,
                    "json_valid": result.get("json_valid"),
                    "elapsed_seconds": round(result.get("elapsed_seconds", 0), 3),
                    "usage": result.get("usage"),
                }
            except Exception as exc:  # noqa: BLE001
                out["guard_warnings"].append(f"erreur_enrichissement_llm:{exc}")
                out["enrichissement"] = rule_enrichment(out, previous_text_segment)
        else:
            out["enrichissement"] = rule_enrichment(out, previous_text_segment)

        previous_text_segment = out

    document = {
        "metadata": {
            "source_name": source_name,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "use_llm": use_llm,
            "model_correction": model_correction if use_llm else "rules",
            "model_enrichissement": model_enrichissement if use_llm else "rules",
            "llm_correction_mode": llm_correction_mode,
            "enrichissement_mode": enrichissement_mode,
            "segments_source_count": original_segment_count,
            "segments_after_normalisation": len(processed),
            "normalisation_segments": "normalisation contextuelle des gaps INFO ; pas de fusion au-delà de 10 s ; gaps fusionnés affichés comme pauses possibles ; déduplication des hésitations identiques autour d’un court INFO pour un même locuteur ; réparation des ponctuations terminales isolées en début de segment sans déplacement de mots ; fusion des tours continus du même locuteur sans limite dure ; redécoupage près de 60 s à une fin de phrase complète",
            "principle": "fidélité à la parole originale ; pas de normalisation grammaticale automatique",
        },
        "preamble_original": preamble,
        "segments": processed,
    }
    smooth_themes(document)
    return document
