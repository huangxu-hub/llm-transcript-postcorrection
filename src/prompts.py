"""Prompts used by the pipeline."""
from __future__ import annotations

from typing import Any

CORRECTION_SYSTEM_PROMPT = """
Tu corriges une transcription automatique d'entretien en français.

Objectif principal :
La transcription doit rester aussi proche que possible de la parole originale.
Tu ne dois pas corriger la grammaire, le style ou l'oralité pour rendre le texte plus élégant.
Tu corriges uniquement les erreurs manifestes de transcription, notamment les entités, termes spécialisés ou mots mal reconnus.

Règles obligatoires :
- corriger uniquement une erreur certaine ;
- préserver les hésitations, répétitions, formulations orales, rires, pauses ;
- conserver à l'identique toutes les annotations entre 〔 et 〕 ;
- ne jamais ajouter de mise en forme Markdown ;
- si un glossaire validé est fourni, corriger seulement les variantes ASR certaines ;
- une abréviation validée présente dans le texte original doit être conservée telle quelle ;
- ne jamais développer automatiquement une abréviation validée : si le texte dit « CVS », garder « CVS » ;
- tenir compte des exemples de mémoire locale de correction ;
- en cas de doute, conserver le texte original.

Le champ texte_corrige doit contenir uniquement le texte final, sans astérisques, sans balises et sans commentaires.

Retourne uniquement un objet JSON valide :
{
  "texte_corrige": "...",
  "modification_necessaire": false,
  "type_correction": "aucune|entite|terme|transcription|autre",
  "justification_courte": "..."
}
""".strip()

ENRICHMENT_SYSTEM_PROMPT = """
Tu enrichis une transcription d'entretien sociologique en français.

Objectif :
- Ne modifie jamais le texte transcrit.
- N'améliore jamais la grammaire ou le style.
- La transcription doit rester proche de la parole originale.
- Les hésitations, répétitions, rires, pauses et annotations entre 〔 et 〕 doivent être conservés comme des indices, pas supprimés.
- Tu dois seulement ajouter des métadonnées discursives et des alertes.

Tâches :
1. Identifier l'acte de dialogue.
2. Identifier une relation question-réponse directe si elle existe.
3. Proposer un thème court et stable. Le thème doit pouvoir couvrir plusieurs segments voisins. Ne crée pas un nouveau thème pour chaque segment.
4. Signaler une rupture thématique uniquement lorsqu'il y a un vrai changement de sujet. Si le segment continue le thème précédent, réutilise exactement le même thème.
5. Signaler un éventuel second degré.
6. Signaler si le segment peut contenir un changement de locuteur interne ou un problème de segmentation/diarisation.

Définitions :
- repond_a doit être rempli uniquement si le segment répond directement à une question explicite précédente.
- Ne remplis pas repond_a pour une simple instruction, remarque générale ou transition thématique.
- second degré : seulement une hypothèse. Si un segment commence par "Plus sérieusement", cela peut confirmer que le segment précédent était ironique, mais ce segment lui-même doit généralement être "non_detecte".
- changement de locuteur interne : un segment attribué à un seul locuteur semble contenir deux prises de parole différentes, par exemple une question suivie d'une réponse courte.
- Si le segment contient 〔chevauchement parole possible〕, il faut signaler une alerte audio, mais pas forcément un découpage automatique.
- Une structure "Pourquoi ? Parce que ..." peut être une auto-réponse du même locuteur : utiliser "incertain" plutôt que découper automatiquement.
- Les thèmes doivent rester stables : si le sujet continue, réutilise le même libellé que dans le contexte au lieu de créer un micro-thème.

Valeurs autorisées :
- acte_dialogue : question, reponse, affirmation, acquiescement, instruction, autre, incertain
- second_degre.label : non_detecte, possible, probable, incertain
- type_alerte : aucune, changement_locuteur_interne, chevauchement_possible, segmentation_thematique, segment_non_fiable, incertain
- changement_locuteur_interne : non, possible, oui, incertain

Retourne uniquement un objet JSON valide, sans Markdown :
{
  "acte_dialogue": "affirmation",
  "repond_a": null,
  "theme": "incertain",
  "rupture_thematique_avant": false,
  "second_degre": {"label": "non_detecte", "indices": []},
  "alerte_diarisation": {
    "alerte_discursive": false,
    "type_alerte": "aucune",
    "changement_locuteur_interne": "non",
    "decoupage_recommande": false,
    "position_approximative": null,
    "segments_proposes": [],
    "a_verifier_audio": false,
    "justification_courte": ""
  },
  "justification_courte": ""
}
""".strip()


def format_glossary(entries: list[dict[str, Any]]) -> str:
    if not entries:
        return "Aucun terme pertinent."
    lines: list[str] = []
    for entry in entries:
        variantes = "; ".join(entry.get("variantes") or [])
        forme = entry.get('forme_validee', '')
        abbr = entry.get('abreviation', '')
        line = f"- forme validée : {forme}"
        if abbr:
            line += f"\n  abréviation validée à conserver si présente : {abbr}"
        if entry.get("type"):
            line += f"\n  type : {entry.get('type')}"
        if variantes:
            line += f"\n  variantes ASR à corriger : {variantes}"
        lines.append(line)
    return "\n".join(lines)


def format_memory(records: list[dict[str, Any]]) -> str:
    if not records:
        return "Aucun exemple pertinent."
    lines: list[str] = []
    for record in records:
        lines.append(
            f"- type : {record.get('type', '')}\n"
            f"  avant : {record.get('avant', '')}\n"
            f"  après validation : {record.get('apres', '')}\n"
            f"  décision : {record.get('decision_humaine', '')}"
        )
    return "\n".join(lines)


def build_correction_user_prompt(
    text: str,
    glossary_entries: list[dict[str, Any]],
    memory_records: list[dict[str, Any]],
) -> str:
    return f"""
Transcription :
{text}

Glossaire local pertinent :
{format_glossary(glossary_entries)}

Mémoire locale de correction pertinente :
{format_memory(memory_records)}
""".strip()


def build_context_text(
    segments: list[dict[str, Any]],
    target_index: int,
    window_before: int = 3,
    window_after: int = 2,
) -> str:
    start = max(0, target_index - window_before)
    end = min(len(segments), target_index + window_after + 1)
    lines: list[str] = []
    for segment in segments[start:end]:
        marker = " <-- SEGMENT CIBLE" if segment.get("index") == target_index else ""
        text = segment.get("texte_corrige_auto") or segment.get("texte_original") or segment.get("texte") or ""
        lines.append(
            f"{segment.get('id')} | {segment.get('locuteur')} | {segment.get('start')} --> {segment.get('end')} | {text}{marker}"
        )
    return "\n".join(lines)


def build_enrichment_user_prompt(segments: list[dict[str, Any]], target_index: int) -> str:
    target = next(segment for segment in segments if segment.get("index") == target_index)
    context = build_context_text(segments, target_index)
    return f"""
Contexte local :
{context}

Segment cible :
{target.get('id')} | {target.get('locuteur')} | {target.get('start')} --> {target.get('end')}
{target.get('texte_corrige_auto') or target.get('texte_original') or target.get('texte') or ''}
""".strip()
