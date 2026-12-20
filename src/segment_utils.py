"""Utilities for transcript segment smoothing and editor operations.

The goal of these rules is readability and traceability. They fix obvious
segmentation artifacts caused by diarisation/ASR without pretending that the
text layer can replace listening to the audio.
"""
from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

SHORT_INFO_THRESHOLD_SECONDS = 2.5
MAX_MERGED_INFO_GAP_SECONDS = 10.0
AUTO_MERGE_MAX_SECONDS = 60.0  # conservé comme durée cible pour compatibilité
TARGET_SEGMENT_SECONDS = 60.0
MIN_SENTENCE_SEGMENT_SECONDS = 45.0
MAX_SENTENCE_SEGMENT_SECONDS = 75.0
PAUSE_LONGUE = "〔pause longue〕"
HESITATION = "〔hésitation possible〕"
PAUSE_CANDIDATE = "〔pause candidate / seuil à vérifier〕"

ZONE_RE = re.compile(
    r"zone\s+non\s+transcrite\s+possible\s*:\s*(?P<duration>[0-9]+(?:[\.,][0-9]+)?)\s*s",
    flags=re.IGNORECASE,
)

PAUSE_LONGUE_RE = re.compile(r"〔\s*pause\s+longue\s*〕", flags=re.IGNORECASE)
HESITATION_RE = re.compile(r"〔\s*hésitation\s+possible\s*〕", flags=re.IGNORECASE)
PAUSE_CANDIDATE_RE = re.compile(
    r"〔\s*pause\s+candidate\s*/\s*seuil\s+à\s+vérifier\s*〕",
    flags=re.IGNORECASE,
)
TRAILING_HESITATION_RE = re.compile(
    r"〔\s*hésitation\s+possible\s*〕\s*$",
    flags=re.IGNORECASE,
)
TRAILING_PAUSE_CANDIDATE_RE = re.compile(
    r"〔\s*pause\s+candidate\s*/\s*seuil\s+à\s+vérifier\s*〕\s*$",
    flags=re.IGNORECASE,
)
INITIAL_WORD_LABEL_GROUP_RE = re.compile(
    r"^(?P<prefix>\s*(?:[-–—]\s*)?[A-Za-zÀ-ÖØ-öø-ÿ0-9'’]+"
    r"(?:\s*[,;:–—-]+)?)"
    r"(?P<labels>(?:\s*〔[^〕]+〕)+)",
    flags=re.IGNORECASE,
)
INITIAL_WORD_HESITATION_RE = re.compile(
    r"^(?P<prefix>\s*(?:[-–—]\s*)?[A-Za-zÀ-ÖØ-öø-ÿ0-9'’]+)"
    r"\s*〔\s*hésitation\s+possible\s*〕\s*",
    flags=re.IGNORECASE,
)
INLINE_PAUSE_POSSIBLE_RE = re.compile(
    r"〔\s*pause\s+possible\s*:\s*[0-9]+(?:[\.,][0-9]+)?\s*s\s*〕",
    flags=re.IGNORECASE,
)
INITIAL_WORD_PAUSE_RE = re.compile(
    r"^(?P<prefix>\s*(?:[-–—]\s*)?[A-Za-zÀ-ÖØ-öø-ÿ0-9'’]+)\s*〔\s*pause\s+longue\s*〕\s*",
    flags=re.IGNORECASE,
)
INITIAL_PAUSE_RE = re.compile(r"^\s*〔\s*pause\s+longue\s*〕\s*", flags=re.IGNORECASE)

# Broader set of endings that often indicate a cut phrase.
INCOMPLETE_END_RE = re.compile(
    r"(?:"
    r"\b(?:le|la|les|un|une|du|de|des|d'|l'|c|c'|c'est|c’était|c'etait|"
    r"dans|avec|pour|par|sur|en|et|ou|mais|que|qui|qu'|dont|où|au|aux|ce|cet|cette|ces)\s*"
    r"|\b(?:c'est|c’était|c'etait)\s+(?:un|une|le|la|les)\s*"
    r"|[,;:]\s*"
    r"|\.\.\.\s*"
    r")$",
    flags=re.IGNORECASE,
)


STRONG_INCOMPLETE_END_RE = re.compile(
    r"(?:"
    r"\b(?:le|la|les|un|une|du|de|des|d'|l'|c|c'|dans|avec|pour|par|sur|en|que|qui|qu'|au|aux|ce|cet|cette|ces)\s*"
    r"|\b(?:c'est|c’était|c'etait)\s+(?:un|une|le|la|les)\s*"
    r")$",
    flags=re.IGNORECASE,
)

LOWERCASE_START_RE = re.compile(
    r"^\s*(?:[-–—]\s*)?(?:[a-zàâäéèêëîïôöùûüç]|'|’)",
)
CONTINUATION_CONNECTOR_START_RE = re.compile(
    r"^\s*(?:[-–—]\s*)?(?:dans\b|de\b|du\b|des\b|d'|l'|qui\b|que\b|qu'|où\b|et\b|ou\b|mais\b|parce\b|puisque\b|donc\b|enfin\b)",
    flags=re.IGNORECASE,
)

APOSTROPHE_SPLIT_END_RE = re.compile(r"(?P<before>.*?)(?P<frag>\b(?:[CcLlDdJjNnMmTtSs]|[Qq]u))\s*$", flags=re.DOTALL)
APOSTROPHE_START_RE = re.compile(r"^\s*(['’][A-Za-zÀ-ÖØ-öø-ÿ].*)", flags=re.DOTALL)

# Ponctuation terminale isolée au début du segment suivant. Seuls les signes
# qui ferment clairement une phrase sont concernés : les virgules, deux-points
# et points-virgules restent intacts afin de ne pas modifier la prosodie.
LEADING_TERMINAL_PUNCTUATION_RE = re.compile(
    r"^\s*(?P<punct>(?:[?!…]+|\.{1,3})[\"'»”’)\]]*)(?P<rest>\s*.*)$",
    flags=re.DOTALL,
)
TERMINAL_PUNCTUATION_END_RE = re.compile(
    r"(?:[?!…]+|\.{1,3})[\"'»”’)\]]*\s*$"
)

TEXT_FIELDS = ("texte", "texte_original", "texte_corrige_auto", "texte_version_actuelle", "texte_final")

BOUNDARY_SENTENCE_END_RE = re.compile(r"[.!?…]+(?:[\"'»”’\)\]]*)")
BOUNDARY_TRAILING_MARKERS_RE = re.compile(r"^(?:\s*〔[^〕]+〕\s*)+")
BOUNDARY_TERMINAL_END_RE = re.compile(r"[.!?…]+(?:[\"'»”’\)\]]*)\s*$")
BOUNDARY_LOWERCASE_START_RE = re.compile(
    r"^\s*(?:[-–—]\s*)?(?:〔[^〕]+〕\s*)*(?:[a-zàâäéèêëîïôöùûüç]|['’])"
)


def suggest_leading_boundary_fragment(text: str) -> str:
    """Propose un fragment au début du passage de droite.

    La proposition privilégie la première phrase complète. À défaut, elle prend
    la première proposition, puis un petit groupe de mots. Le texte retourné est
    toujours un préfixe exact du passage afin que l'utilisateur puisse le valider
    ou le raccourcir sans réattribution automatique.
    """
    value = str(text or "").strip()
    if not value:
        return ""
    sentence = BOUNDARY_SENTENCE_END_RE.search(value)
    if sentence:
        return value[: sentence.end()].strip()
    clause = re.search(r"[,;:]", value)
    if clause and clause.end() >= 8:
        return value[: clause.end()].strip()
    words = list(re.finditer(r"\S+", value))
    if not words:
        return ""
    end = words[min(len(words), 12) - 1].end()
    return value[:end].strip()


def suggest_trailing_boundary_fragment(text: str) -> str:
    """Propose la dernière phrase ou proposition du passage de gauche."""
    value = str(text or "").strip()
    if not value:
        return ""
    ends = list(BOUNDARY_SENTENCE_END_RE.finditer(value))
    if ends:
        # Le dernier signe peut déjà terminer le passage ; chercher alors le
        # précédent afin de récupérer la dernière phrase entière.
        usable = ends[-1]
        if usable.end() >= len(value.rstrip()) and len(ends) >= 2:
            usable = ends[-2]
        candidate = value[usable.end() :].strip()
        candidate = BOUNDARY_TRAILING_MARKERS_RE.sub("", candidate).strip()
        if candidate:
            return candidate
    clauses = list(re.finditer(r"[,;:]", value))
    if clauses:
        candidate = value[clauses[-1].end() :].strip()
        candidate = BOUNDARY_TRAILING_MARKERS_RE.sub("", candidate).strip()
        if candidate:
            return candidate
    words = list(re.finditer(r"\S+", value))
    if not words:
        return ""
    start = words[max(0, len(words) - 12)].start()
    return value[start:].strip()


def boundary_suspicion_reasons(
    left_text: str,
    right_text: str,
    left_end: str | None = None,
    right_start: str | None = None,
) -> list[str]:
    """Décrit les indices simples d'une frontière de locuteur suspecte.

    Ces indices servent uniquement à attirer l'attention dans l'éditeur. Ils ne
    déclenchent jamais un déplacement automatique de mots.
    """
    reasons: list[str] = []
    left = str(left_text or "").strip()
    right = str(right_text or "").strip()
    left_without_markers = re.sub(r"(?:\s*〔[^〕]+〕\s*)+$", "", left).rstrip()
    if left_without_markers and not BOUNDARY_TERMINAL_END_RE.search(left_without_markers):
        reasons.append("le passage de gauche semble syntaxiquement inachevé")
    if right and BOUNDARY_LOWERCASE_START_RE.search(right):
        reasons.append("le passage de droite commence par une minuscule")
    left_end_s = parse_time_seconds(left_end)
    right_start_s = parse_time_seconds(right_start)
    if left_end_s is not None and right_start_s is not None and right_start_s < left_end_s:
        overlap = left_end_s - right_start_s
        reasons.append(f"les timecodes se chevauchent de {overlap:.2f} s")
    return reasons


def join_boundary_text(left: str, right: str) -> str:
    """Assemble deux fragments sans altérer leur ponctuation."""
    left_value = str(left or "").rstrip()
    right_value = str(right or "").lstrip()
    if not left_value:
        return right_value
    if not right_value:
        return left_value
    if right_value[0] in ",.;:?!…)]}»”" or left_value[-1] in "'’-–—":
        return left_value + right_value
    return left_value + " " + right_value


def transfer_boundary_fragment(
    left_text: str,
    right_text: str,
    direction: str,
    fragment: str,
) -> tuple[str, str]:
    """Déplace un préfixe ou un suffixe exact entre deux passages voisins.

    ``right_to_left`` déplace le début du passage de droite vers la gauche.
    ``left_to_right`` déplace la fin du passage de gauche vers la droite.
    Aucun mot n'est deviné : le fragment doit être présent exactement au bord de
    la frontière et les deux passages doivent rester non vides.
    """
    left = str(left_text or "").strip()
    right = str(right_text or "").strip()
    chosen = str(fragment or "").strip()
    if not chosen:
        raise ValueError("Le fragment à déplacer est vide.")
    if direction == "right_to_left":
        if not right.startswith(chosen):
            raise ValueError("Le fragment doit correspondre exactement au début du passage de droite.")
        remaining_right = right[len(chosen) :].lstrip()
        if not remaining_right:
            raise ValueError("Le déplacement viderait le passage de droite. Utilisez plutôt la fusion simple.")
        return join_boundary_text(left, chosen), remaining_right
    if direction == "left_to_right":
        if not left.endswith(chosen):
            raise ValueError("Le fragment doit correspondre exactement à la fin du passage de gauche.")
        remaining_left = left[: len(left) - len(chosen)].rstrip()
        if not remaining_left:
            raise ValueError("Le déplacement viderait le passage de gauche. Utilisez plutôt la fusion simple.")
        return remaining_left, join_boundary_text(chosen, right)
    raise ValueError("Direction de déplacement inconnue.")


def parse_time_seconds(value: str | None) -> float | None:
    try:
        if not value:
            return None
        h, m, s = str(value).split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    except Exception:
        return None


def format_time_seconds(value: float) -> str:
    value = max(value, 0.0)
    h = int(value // 3600)
    value -= h * 3600
    m = int(value // 60)
    s = value - m * 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def segment_duration(segment: dict[str, Any]) -> float | None:
    start = parse_time_seconds(segment.get("start"))
    end = parse_time_seconds(segment.get("end"))
    if start is None or end is None or end < start:
        return None
    return end - start


def total_duration(first: dict[str, Any], second: dict[str, Any]) -> float | None:
    start = parse_time_seconds(first.get("start"))
    end = parse_time_seconds(second.get("end"))
    if start is None or end is None or end < start:
        return None
    return end - start


def extract_info_gap_seconds(text: str) -> float | None:
    match = ZONE_RE.search(str(text or ""))
    if not match:
        return None
    raw = match.group("duration").replace(",", ".")
    try:
        return float(raw)
    except ValueError:
        return None


def zone_marker(duration_seconds: float) -> str:
    return f"〔zone non transcrite possible : {duration_seconds:.2f} s〕"


def merged_pause_marker(duration_seconds: float) -> str:
    """Readable marker used only when an INFO gap is merged into speech."""
    return f"〔pause possible : {duration_seconds:.2f} s〕"


def ends_with_pause_longue(text: str) -> bool:
    return bool(re.search(r"〔\s*pause\s+longue\s*〕\s*$", str(text or "").strip(), flags=re.IGNORECASE))


def append_pause_longue(text: str) -> str:
    text = str(text or "").rstrip()
    if not text:
        return PAUSE_LONGUE
    if ends_with_pause_longue(text):
        return text
    return f"{text}{PAUSE_LONGUE}"


def strip_redundant_initial_pause_longue_text(text: str) -> tuple[str, bool]:
    value = str(text or "")
    new_value, n = INITIAL_WORD_PAUSE_RE.subn(lambda m: m.group("prefix") + " ", value, count=1)
    if n:
        return new_value.lstrip(), True
    new_value, n = INITIAL_PAUSE_RE.subn("", value, count=1)
    if n:
        return new_value.lstrip(), True
    return value, False


WEAK_MARKERS: dict[str, tuple[re.Pattern[str], re.Pattern[str], str]] = {
    "hesitation_possible": (HESITATION_RE, TRAILING_HESITATION_RE, HESITATION),
    "pause_candidate": (
        PAUSE_CANDIDATE_RE,
        TRAILING_PAUSE_CANDIDATE_RE,
        PAUSE_CANDIDATE,
    ),
}


def strip_redundant_initial_weak_marker_text(
    text: str,
    marker_key: str,
) -> tuple[str, bool]:
    """Supprimer un marqueur faible répété après le premier mot.

    Les autres annotations accolées au même mot, par exemple ``〔toux〕``, sont
    conservées. Une ponctuation neutre placée après le premier mot (virgule,
    deux-points, point-virgule ou tiret, par exemple
    ``Donc,〔hésitation possible〕``) est également conservée. Les points de
    suspension, le point d’interrogation et le point d’exclamation ne sont pas
    concernés, car ils peuvent eux-mêmes signaler une hésitation ou une rupture.
    La fonction ne déplace aucun mot et ne modifie que le marqueur demandé.
    """
    value = str(text or "")
    marker_data = WEAK_MARKERS.get(marker_key)
    if marker_data is None:
        return value, False
    marker_re, _, _ = marker_data
    match = INITIAL_WORD_LABEL_GROUP_RE.match(value)
    if not match:
        return value, False
    labels = match.group("labels")
    cleaned_labels, count = marker_re.subn("", labels)
    if not count:
        return value, False
    tail = value[match.end():].lstrip()
    rebuilt = f"{match.group('prefix')}{cleaned_labels}"
    if tail:
        rebuilt = f"{rebuilt} {tail}"
    return rebuilt.strip(), True


def strip_redundant_initial_hesitation_text(text: str) -> tuple[str, bool]:
    """Retirer une hésitation répétée juste après le premier mot."""
    return strip_redundant_initial_weak_marker_text(text, "hesitation_possible")


def deduplicate_weak_markers_across_inline_pause_text(text: str) -> str:
    """Dédupliquer un marqueur faible autour d'une ``pause possible``.

    Le marqueur placé avant la pause est conservé. Le même marqueur situé dans
    le groupe d'annotations du premier mot suivant est supprimé, tandis que les
    annotations différentes (toux, rire, chevauchement, etc.) restent intactes.
    """
    value = str(text or "")
    position = 0
    while True:
        pause_match = INLINE_PAUSE_POSSIBLE_RE.search(value, position)
        if not pause_match:
            break
        before = value[: pause_match.start()]
        after = value[pause_match.end() :]
        leading_match = re.match(r"\s*", after)
        leading_space = leading_match.group(0) if leading_match else ""
        after_body = after[len(leading_space) :]
        changed = False
        for marker_key, (_, trailing_re, _) in WEAK_MARKERS.items():
            if not trailing_re.search(before.rstrip()):
                continue
            cleaned_body, did_change = strip_redundant_initial_weak_marker_text(
                after_body,
                marker_key,
            )
            if did_change:
                value = (
                    before
                    + value[pause_match.start() : pause_match.end()]
                    + leading_space
                    + cleaned_body
                )
                changed = True
                break
        position = pause_match.end()
        if not changed:
            continue
    return value


def normalise_oral_markers_text(text: str) -> str:
    """Reduce duplicated pause/hesitation markers while preserving oral traces."""
    value = str(text or "")
    # Exact duplicate markers.
    value = re.sub(r"(?:\s*〔\s*pause\s+longue\s*〕\s*){2,}", PAUSE_LONGUE, value, flags=re.IGNORECASE)
    value = re.sub(r"(?:\s*〔\s*hésitation\s+possible\s*〕\s*){2,}", HESITATION, value, flags=re.IGNORECASE)
    value = re.sub(
        r"(?:\s*〔\s*pause\s+candidate\s*/\s*seuil\s+à\s+vérifier\s*〕\s*){2,}",
        PAUSE_CANDIDATE,
        value,
        flags=re.IGNORECASE,
    )
    # Deux étiquettes de pause adjacentes décrivent le même phénomène :
    # conserver la formulation prudente et supprimer ``pause longue``.
    value = re.sub(
        r"\s*〔\s*pause\s+candidate\s*/\s*seuil\s+à\s+vérifier\s*〕\s*〔\s*pause\s+longue\s*〕",
        PAUSE_CANDIDATE,
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(
        r"\s*〔\s*pause\s+longue\s*〕\s*〔\s*pause\s+candidate\s*/\s*seuil\s+à\s+vérifier\s*〕",
        PAUSE_CANDIDATE,
        value,
        flags=re.IGNORECASE,
    )
    # When hesitation is immediately followed by a long pause, the pause is the
    # more useful readable marker.
    value = re.sub(r"\s*〔\s*hésitation\s+possible\s*〕\s*〔\s*pause\s+longue\s*〕", PAUSE_LONGUE, value, flags=re.IGNORECASE)
    value = re.sub(r"\s*〔\s*pause\s+longue\s*〕\s*〔\s*hésitation\s+possible\s*〕", PAUSE_LONGUE, value, flags=re.IGNORECASE)
    # After an explicit pause marker, remove very mechanical hesitations after
    # the first word of the next clause.
    value = re.sub(
        r"(〔\s*pause\s+longue\s*〕\s+)(Et|Donc|Alors|Ça|Il|Elle|On|Nous|Vous|Moi|La|Le|Les|Dans|C'est)\s*〔\s*hésitation\s+possible\s*〕\s+",
        r"\1\2 ",
        value,
        flags=re.IGNORECASE,
    )
    # Dédupliquer aussi les marqueurs faibles autour d’une pause intégrée.
    value = deduplicate_weak_markers_across_inline_pause_text(value)
    # Remove pause after first word at the very beginning; this usually duplicates
    # an existing segment/gap boundary. Hésitation is not removed by this rule.
    value, _ = strip_redundant_initial_pause_longue_text(value)
    # Same cleanup after an inline zone marker.
    value = re.sub(
        r"(〕\s*\n)(Et|Donc|Alors|Ça|Il|Elle|On|Nous|Vous|Moi|La|Le|Les|Dans|C'est)\s*〔\s*hésitation\s+possible\s*〕\s+",
        r"\1\2 ",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"[ \t]{2,}", " ", value)
    value = re.sub(r"\s+([,.;?!])", r"\1", value)
    value = re.sub(r"zone non transcrite possible\s*:", "zone non transcrite possible :", value, flags=re.IGNORECASE)
    return value.strip()


def normalise_oral_markers_segment(segment: dict[str, Any], reason: str = "marqueurs_oraux_normalises") -> dict[str, Any]:
    copied = deepcopy(segment)
    changed = False
    for field in TEXT_FIELDS:
        if field in copied:
            old = str(copied.get(field) or "")
            new = normalise_oral_markers_text(old)
            copied[field] = new
            changed = changed or old != new
    if changed:
        copied.setdefault("normalisation_segments", []).append(reason)
    return copied


def strip_redundant_initial_pause_longue_from_segment(
    segment: dict[str, Any],
    *,
    reason: str = "pause_longue_initiale_supprimee_apres_frontiere",
) -> dict[str, Any]:
    copied = deepcopy(segment)
    changed = False
    for field in TEXT_FIELDS:
        if field in copied:
            cleaned, did_change = strip_redundant_initial_pause_longue_text(str(copied.get(field) or ""))
            copied[field] = cleaned
            changed = changed or did_change
    if changed:
        copied.setdefault("normalisation_segments", []).append(reason)
    return copied


def is_text_segment(segment: dict[str, Any] | None) -> bool:
    return bool(segment) and not bool(segment.get("is_info"))


def is_safe_for_auto_merge(segment: dict[str, Any]) -> bool:
    if bool(segment.get("is_info")):
        return False
    if bool(segment.get("is_warning_segment")):
        return False
    warnings = segment.get("guard_warnings") or []
    if any("non_fiable" in str(w) or "halluc" in str(w) for w in warnings):
        return False
    text = str(segment.get("texte") or segment.get("texte_final") or segment.get("texte_original") or "").lower()
    if "segment probablement halluciné" in text or "non fiable" in text:
        return False
    return True


def renumber_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for i, segment in enumerate(segments):
        segment["index"] = i
        segment.setdefault("id", f"seg_{i + 1:04d}")
    return segments


def representative_text(segment: dict[str, Any]) -> str:
    return str(
        segment.get("texte_final")
        or segment.get("texte_corrige_auto")
        or segment.get("texte_original")
        or segment.get("texte")
        or ""
    )


def _plain(text: str) -> str:
    return re.sub(r"〔[^〕]+〕", "", str(text or "")).strip()




def starts_like_continuation(text: str) -> bool:
    value = str(text or "")
    return bool(LOWERCASE_START_RE.search(value) or CONTINUATION_CONNECTOR_START_RE.search(value))

def looks_continuous_across_gap(previous: dict[str, Any], following: dict[str, Any]) -> bool:
    text1 = _plain(representative_text(previous))
    text2 = _plain(representative_text(following))
    if not text1 or not text2:
        return False
    if INCOMPLETE_END_RE.search(text1):
        return True
    if starts_like_continuation(text2):
        return True
    first = text2.lstrip()[:1]
    return bool(first and first.islower())


def combine_texts(text1: str, text2: str, connector: str | None = None) -> str:
    left = str(text1 or "").rstrip()
    right = str(text2 or "").lstrip()
    if not left:
        return normalise_oral_markers_text(right)
    if not right:
        return normalise_oral_markers_text(left)
    if connector == PAUSE_LONGUE:
        if ends_with_pause_longue(left):
            return normalise_oral_markers_text(f"{left} {right}".strip())
        return normalise_oral_markers_text(f"{left}{PAUSE_LONGUE} {right}".strip())
    if connector and (
        "zone non transcrite possible" in connector
        or "pause possible" in connector
    ):
        return normalise_oral_markers_text(f"{left}\n{connector}\n{right}".strip())
    if connector:
        return normalise_oral_markers_text(f"{left}{connector} {right}".strip())
    # Apostrophe split: "C" + "'est", "l" + "'université".
    if re.search(r"\b(?:[CcLlDdJjNnMmTtSs]|[Qq]u)$", _plain(left)) and re.match(r"^['’]", right):
        return normalise_oral_markers_text(f"{left}{right}".strip())
    return normalise_oral_markers_text(f"{left} {right}".strip())


def merge_segment_dicts(
    first: dict[str, Any],
    second: dict[str, Any],
    *,
    reason: str = "fusion_auto",
    connector: str | None = None,
    gap_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged = deepcopy(first)
    base_first = representative_text(first)
    base_second = representative_text(second)
    merged["texte"] = combine_texts(first.get("texte", base_first), second.get("texte", base_second), connector)

    for field in ("texte_original", "texte_corrige_auto", "texte_version_actuelle", "texte_final"):
        if field in first or field in second:
            merged[field] = combine_texts(first.get(field, base_first), second.get(field, base_second), connector)

    merged["utiliser_version_actuelle"] = (
        str(merged.get("texte_final") or "") != str(merged.get("texte_original") or "")
        or bool(first.get("utiliser_version_actuelle"))
        or bool(second.get("utiliser_version_actuelle"))
    )
    merged["end"] = second.get("end", first.get("end"))
    merged["is_info"] = False
    merged["is_warning_segment"] = bool(first.get("is_warning_segment")) or bool(second.get("is_warning_segment"))
    ids: list[Any] = []
    ids.extend(first.get("merged_segment_ids") or [first.get("id")])
    ids.extend(second.get("merged_segment_ids") or [second.get("id")])
    merged["merged_segment_ids"] = [item for item in ids if item]
    merged["normalisation_segments"] = (
        list(first.get("normalisation_segments") or [])
        + list(second.get("normalisation_segments") or [])
        + [reason]
    )
    if gap_metadata:
        merged.setdefault("gaps_fusionnes", []).append(gap_metadata)
    merged["corrections"] = list(first.get("corrections") or []) + list(second.get("corrections") or [])
    return normalise_oral_markers_segment(merged)


def normalise_info_gap_segments(
    segments: list[dict[str, Any]],
    threshold_seconds: float = SHORT_INFO_THRESHOLD_SECONDS,
    max_merged_duration: float = AUTO_MERGE_MAX_SECONDS,
) -> list[dict[str, Any]]:
    working = [deepcopy(s) for s in segments]
    result: list[dict[str, Any]] = []
    i = 0
    while i < len(working):
        segment = deepcopy(working[i])
        duration = extract_info_gap_seconds(segment.get("texte", "")) if segment.get("is_info") else None
        if not segment.get("is_info") or duration is None:
            result.append(normalise_oral_markers_segment(segment))
            i += 1
            continue

        previous = result[-1] if result else None
        following = working[i + 1] if i + 1 < len(working) else None
        previous_is_text = is_text_segment(previous)
        following_is_text = is_text_segment(following)
        gap_metadata = {
            "source_segment_id": segment.get("id"),
            "duration_seconds": round(float(duration), 3),
            "texte_original_info": segment.get("texte", ""),
        }

        if previous_is_text and following_is_text:
            assert previous is not None and following is not None
            same_speaker = previous.get("locuteur") == following.get("locuteur")
            can_merge_pair = (
                is_safe_for_auto_merge(previous)
                and is_safe_for_auto_merge(following)
                and _same_discursive_context(previous, following, check_time_gap=False)
            )
            if same_speaker and can_merge_pair:
                following_clean = strip_redundant_initial_pause_longue_from_segment(
                    following,
                    reason="pause_longue_initiale_supprimee_apres_info_fusionne",
                )
                if duration <= threshold_seconds:
                    result[-1] = merge_segment_dicts(
                        previous,
                        following_clean,
                        reason="info_court_fusionne_en_pause_longue_meme_locuteur",
                        connector=PAUSE_LONGUE,
                        gap_metadata={**gap_metadata, "affichage": "pause_longue"},
                    )
                    i += 2
                    continue
                if (
                    duration <= MAX_MERGED_INFO_GAP_SECONDS
                    and looks_continuous_across_gap(previous, following)
                ):
                    result[-1] = merge_segment_dicts(
                        previous,
                        following_clean,
                        reason="info_fusionne_inline_comme_pause_possible",
                        connector=merged_pause_marker(float(duration)),
                        gap_metadata={**gap_metadata, "affichage": "pause_possible_inline"},
                    )
                    i += 2
                    continue

            if not same_speaker:
                working[i + 1] = strip_redundant_initial_pause_longue_from_segment(
                    following,
                    reason="pause_longue_initiale_supprimee_apres_gap_interlocuteur",
                )
                if duration <= threshold_seconds:
                    # Attach the short silence to the previous turn's time span so
                    # timestamps remain continuous even when the INFO line is hidden.
                    previous["end"] = segment.get("end", previous.get("end"))
                    previous.setdefault("gaps_interlocuteurs_sans_affichage", []).append(
                        {**gap_metadata, "affichage": "non_affiche_frontiere_locuteur"}
                    )
                    previous.setdefault("normalisation_segments", []).append(
                        "info_court_supprime_frontiere_locuteur"
                    )
                    result[-1] = normalise_oral_markers_segment(previous)
                    i += 1
                    continue
                result.append(segment)
                i += 1
                continue

        if previous_is_text and duration <= threshold_seconds:
            assert previous is not None
            for field in TEXT_FIELDS:
                if field in previous:
                    previous[field] = append_pause_longue(str(previous.get(field) or ""))
            previous["end"] = segment.get("end", previous.get("end"))
            previous.setdefault("gaps_fusionnes", []).append({**gap_metadata, "affichage": "pause_longue_fin"})
            previous.setdefault("normalisation_segments", []).append("info_court_fusionne_en_pause_longue")
            result[-1] = normalise_oral_markers_segment(previous)
            i += 1
            continue

        result.append(segment)
        i += 1
    return renumber_segments(result)


def deduplicate_weak_markers_across_short_info(
    segments: list[dict[str, Any]],
    max_gap_seconds: float = MAX_MERGED_INFO_GAP_SECONDS,
) -> list[dict[str, Any]]:
    """Dédupliquer des marqueurs faibles de part et d'autre d'un court INFO.

    La zone INFO reste indépendante. Pour un même locuteur et dans le même
    contexte discursif, le marqueur situé à la fin du passage précédent est
    conservé. Le marqueur identique présent dans le groupe d'annotations du
    premier mot suivant est supprimé. Les annotations différentes, comme
    ``〔toux〕``, restent intactes. Aucune déduplication ne traverse une rupture
    thématique ou un changement de thème.
    """
    result = [deepcopy(segment) for segment in segments]
    for index in range(1, len(result) - 1):
        info = result[index]
        if not info.get("is_info"):
            continue
        duration = extract_info_gap_seconds(info.get("texte", ""))
        if duration is None or duration > max_gap_seconds:
            continue

        previous = result[index - 1]
        following = result[index + 1]
        if not is_text_segment(previous) or not is_text_segment(following):
            continue
        if not _same_discursive_context(previous, following, check_time_gap=False):
            continue

        changed_markers: list[str] = []
        previous_text = representative_text(previous)
        following_text = representative_text(following)
        for marker_key, (_, trailing_re, _) in WEAK_MARKERS.items():
            if not trailing_re.search(previous_text):
                continue
            _, preview_changed = strip_redundant_initial_weak_marker_text(
                following_text,
                marker_key,
            )
            if not preview_changed:
                continue

            changed = False
            for field in TEXT_FIELDS:
                if field not in following:
                    continue
                cleaned, did_change = strip_redundant_initial_weak_marker_text(
                    str(following.get(field) or ""),
                    marker_key,
                )
                following[field] = cleaned
                changed = changed or did_change
            if changed:
                changed_markers.append(marker_key)
                following_text = representative_text(following)

        if changed_markers:
            following.setdefault("normalisation_segments", []).append(
                "marqueur_faible_initial_duplique_supprime_apres_info_court"
            )
            following.setdefault("marqueurs_dupliques_supprimes", []).extend(
                changed_markers
            )
            result[index + 1] = normalise_oral_markers_segment(following)

    return renumber_segments(result)


def deduplicate_hesitation_across_short_info(
    segments: list[dict[str, Any]],
    max_gap_seconds: float = MAX_MERGED_INFO_GAP_SECONDS,
) -> list[dict[str, Any]]:
    """Compatibilité : déléguer à la déduplication des marqueurs faibles."""
    return deduplicate_weak_markers_across_short_info(segments, max_gap_seconds)


def _set_text_fields(segment: dict[str, Any], value: str) -> None:
    for field in TEXT_FIELDS:
        if field in segment:
            segment[field] = value


def _append_to_text_fields(segment: dict[str, Any], fragment: str) -> None:
    for field in TEXT_FIELDS:
        if field in segment:
            segment[field] = combine_texts(str(segment.get(field) or ""), fragment)


def _remove_text_suffix(segment: dict[str, Any], suffix: str) -> None:
    suffix = suffix.strip()
    if not suffix:
        return
    for field in TEXT_FIELDS:
        if field in segment:
            text = str(segment.get(field) or "").rstrip()
            if text.endswith(suffix):
                segment[field] = text[: -len(suffix)].rstrip()


def _prepend_to_text_fields(segment: dict[str, Any], fragment: str) -> None:
    for field in TEXT_FIELDS:
        if field in segment:
            current = str(segment.get(field) or "").lstrip()
            if current.startswith(("'", "’")):
                segment[field] = normalise_oral_markers_text(fragment.rstrip() + current)
            else:
                segment[field] = normalise_oral_markers_text(fragment.rstrip() + " " + current)


def _remove_prefix_from_text_fields(segment: dict[str, Any], prefix: str) -> None:
    prefix = prefix.strip()
    if not prefix:
        return
    for field in TEXT_FIELDS:
        if field in segment:
            text = str(segment.get(field) or "").lstrip()
            if text.startswith(prefix):
                segment[field] = text[len(prefix):].lstrip()


def _leading_terminal_punctuation(text: str) -> tuple[str, str] | None:
    """Séparer une ponctuation terminale placée au début d'un segment."""
    match = LEADING_TERMINAL_PUNCTUATION_RE.match(str(text or ""))
    if not match:
        return None
    return match.group("punct"), match.group("rest").lstrip()


def _append_terminal_punctuation_to_text_fields(
    segment: dict[str, Any], punctuation: str
) -> None:
    """Ajouter la ponctuation au passage précédent sans déplacer de mots."""
    for field in TEXT_FIELDS:
        if field not in segment:
            continue
        value = str(segment.get(field) or "").rstrip()
        if not value or TERMINAL_PUNCTUATION_END_RE.search(value):
            continue
        segment[field] = normalise_oral_markers_text(f"{value}{punctuation}")


def _remove_leading_terminal_punctuation_from_text_fields(
    segment: dict[str, Any]
) -> None:
    """Retirer la ponctuation initiale de tous les champs textuels présents."""
    for field in TEXT_FIELDS:
        if field not in segment:
            continue
        parsed = _leading_terminal_punctuation(str(segment.get(field) or ""))
        if parsed:
            _, rest = parsed
            segment[field] = rest


def repair_misplaced_leading_punctuation(
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rattacher au segment précédent une ponctuation terminale mal placée.

    Aucun mot ne change de locuteur. Si le segment suivant ne contient que la
    ponctuation, il est absorbé et sa fin temporelle est rattachée au passage
    précédent. S'il contient aussi du texte, seul le signe initial est déplacé.
    """
    result = [deepcopy(segment) for segment in segments]
    i = 0
    while i < len(result) - 1:
        current = result[i]
        nxt = result[i + 1]
        if current.get("is_info") or nxt.get("is_info"):
            i += 1
            continue

        current_text = representative_text(current).rstrip()
        parsed = _leading_terminal_punctuation(representative_text(nxt))
        if (
            not current_text
            or parsed is None
            or TERMINAL_PUNCTUATION_END_RE.search(_plain(current_text))
        ):
            i += 1
            continue

        punctuation, rest = parsed
        _append_terminal_punctuation_to_text_fields(current, punctuation)
        current.setdefault("normalisation_segments", []).append(
            "ponctuation_initiale_rattachee_au_segment_precedent"
        )

        if rest.strip():
            _remove_leading_terminal_punctuation_from_text_fields(nxt)
            nxt.setdefault("normalisation_segments", []).append(
                "ponctuation_initiale_deplacee_vers_segment_precedent"
            )
            result[i] = normalise_oral_markers_segment(current)
            result[i + 1] = normalise_oral_markers_segment(nxt)
            i += 1
            continue

        # Segment constitué uniquement de ponctuation : conserver sa trace sans
        # créer un tour de parole artificiel dans la transcription lisible.
        current["end"] = nxt.get("end", current.get("end"))
        source_ids = list(current.get("merged_segment_ids") or [current.get("id")])
        source_ids.extend(nxt.get("merged_segment_ids") or [nxt.get("id")])
        current["merged_segment_ids"] = [value for value in source_ids if value]
        current.setdefault("segments_ponctuation_absorbes", []).append(
            {
                "source_segment_id": nxt.get("id"),
                "locuteur_original": nxt.get("locuteur"),
                "ponctuation": punctuation,
                "start": nxt.get("start"),
                "end": nxt.get("end"),
            }
        )
        current.setdefault("normalisation_segments", []).append(
            "segment_ponctuation_seul_absorbe"
        )
        result[i] = normalise_oral_markers_segment(current)
        del result[i + 1]
        # Ne pas avancer : le nouveau voisin peut lui aussi commencer par un
        # signe terminal isolé.

    return renumber_segments(result)


def first_sentence_fragment(text: str, max_words: int = 14) -> tuple[str, str] | None:
    value = str(text or "").lstrip()
    if not value:
        return None
    match = re.match(r"(.{1,180}?[\.\?!…])\s+(.*)$", value, flags=re.DOTALL)
    if match:
        moved = match.group(1).strip()
        rest = match.group(2).strip()
    else:
        # If no punctuation is available, move only a short fragment up to a comma.
        match = re.match(r"(.{1,120}?,)\s+(.*)$", value, flags=re.DOTALL)
        if not match:
            return None
        moved = match.group(1).strip()
        rest = match.group(2).strip()
    if not rest:
        return None
    if len(moved.split()) > max_words:
        return None
    return moved, rest


def automatic_boundary_score(current: dict[str, Any], nxt: dict[str, Any]) -> int:
    text_current = _plain(representative_text(current))
    text_next = _plain(representative_text(nxt))
    if not text_current or not text_next:
        return 0
    score = 0
    if APOSTROPHE_SPLIT_END_RE.match(text_current) and APOSTROPHE_START_RE.match(text_next):
        score += 5
    if INCOMPLETE_END_RE.search(text_current):
        score += 2
    if re.search(r"[,;:]\s*$|\.\.\.\s*$", text_current):
        score += 2
    if starts_like_continuation(text_next):
        score += 2
    if current.get("locuteur") == nxt.get("locuteur"):
        score += 2
    else:
        score -= 1
    if re.search(r"[\.\?!]\s*$", text_current) and re.match(r"^\s*[A-ZÉÈÀÂÊÎÔÛÇ]", text_next):
        score -= 3
    return score


def auto_repair_syntaxic_boundaries(
    segments: list[dict[str, Any]],
    max_seconds: float = AUTO_MERGE_MAX_SECONDS,
) -> list[dict[str, Any]]:
    """Repair obvious boundary artifacts automatically.

    Cases handled:
    - apostrophe split: ``C`` + ``'est`` -> ``C'est``;
    - incomplete ending + lower-case continuation: move a short first sentence of
      the next segment to the current segment;
    - same-speaker continuous fragments remain eligible for full merge later.
    """
    result = [deepcopy(s) for s in segments]
    i = 0
    while i < len(result) - 1:
        current = result[i]
        nxt = result[i + 1]
        if current.get("is_info") or nxt.get("is_info"):
            i += 1
            continue
        if not is_safe_for_auto_merge(current) or not is_safe_for_auto_merge(nxt):
            i += 1
            continue
        text_current = _plain(representative_text(current)).rstrip()
        text_next = _plain(representative_text(nxt)).lstrip()
        score = automatic_boundary_score(current, nxt)

        different_speakers = current.get("locuteur") != nxt.get("locuteur")
        strong_incomplete = bool(STRONG_INCOMPLETE_END_RE.search(text_current))

        # Across two different speakers, automatic repair must stay conservative:
        # only apostrophe splits or very strong unfinished structures are moved.
        # A comma or "Oui," alone is not sufficient.
        if different_speakers and not strong_incomplete and not (APOSTROPHE_SPLIT_END_RE.match(text_current) and APOSTROPHE_START_RE.match(text_next)):
            i += 1
            continue

        # Apostrophe/contraction split. Usually the orphan letter belongs to the
        # next segment: previous "C" + next "'est..." becomes next "C'est...".
        match_end = APOSTROPHE_SPLIT_END_RE.match(text_current)
        match_start = APOSTROPHE_START_RE.match(text_next)
        if match_end and match_start and score >= 4:
            frag = match_end.group("frag")
            _remove_text_suffix(current, frag)
            _prepend_to_text_fields(nxt, frag)
            current.setdefault("normalisation_segments", []).append("frontiere_apostrophe_reparee_auto")
            nxt.setdefault("normalisation_segments", []).append("frontiere_apostrophe_reparee_auto")
            current.setdefault("garde_fous", []).append("frontiere_apostrophe_reparee_auto")
            result[i] = normalise_oral_markers_segment(current)
            result[i + 1] = normalise_oral_markers_segment(nxt)
            i += 1
            continue

        # Strong incomplete phrase ending. Move a short first sentence from next
        # to current. This fixes cases like "C'est un" / "élément ... . C'est ...".
        if score >= 3 and INCOMPLETE_END_RE.search(text_current) and starts_like_continuation(text_next) and (not different_speakers or strong_incomplete):
            fragment = first_sentence_fragment(representative_text(nxt))
            if fragment:
                moved, rest = fragment
                _append_to_text_fields(current, moved)
                _set_text_fields(nxt, rest)
                current.setdefault("normalisation_segments", []).append("frontiere_syntaxique_reparee_auto")
                nxt.setdefault("normalisation_segments", []).append("frontiere_syntaxique_reparee_auto")
                current.setdefault("guard_warnings", []).append("frontiere_reparee_auto_temps_a_verifier")
                nxt.setdefault("guard_warnings", []).append("frontiere_reparee_auto_temps_a_verifier")
                result[i] = normalise_oral_markers_segment(current)
                result[i + 1] = normalise_oral_markers_segment(nxt)
        i += 1
    return renumber_segments(result)


def _normalised_theme(segment: dict[str, Any]) -> str | None:
    enrich = segment.get("enrichissement")
    if not isinstance(enrich, dict):
        return None
    raw = str(enrich.get("theme_section") or enrich.get("theme") or "").strip()
    if not raw or raw.lower() in {"incertain", "inconnu", "general", "général", "thème général"}:
        return None
    return re.sub(r"\s+", " ", raw).casefold()


def _same_discursive_context(
    first: dict[str, Any],
    second: dict[str, Any],
    *,
    check_time_gap: bool = True,
) -> bool:
    """Return True when two adjacent text segments belong to one speech block.

    Before enrichment, the theme is usually unknown; in that case the absence of
    a speaker change or explicit rupture is enough. When themes already exist,
    contradictory themes prevent the merge.
    """
    if first.get("locuteur") != second.get("locuteur"):
        return False
    enrich_second = second.get("enrichissement")
    if isinstance(enrich_second, dict) and enrich_second.get("rupture_thematique_avant") is True:
        return False
    theme_first = _normalised_theme(first)
    theme_second = _normalised_theme(second)
    if theme_first and theme_second and theme_first != theme_second:
        return False

    end_first = parse_time_seconds(first.get("end"))
    start_second = parse_time_seconds(second.get("start"))
    if check_time_gap and end_first is not None and start_second is not None:
        # A short technical discontinuity remains one continuous turn. Longer
        # gaps should have their own INFO segment and must not be hidden here.
        if start_second - end_first > SHORT_INFO_THRESHOLD_SECONDS:
            return False
    return True


def merge_adjacent_same_speaker_segments(
    segments: list[dict[str, Any]],
    max_seconds: float = AUTO_MERGE_MAX_SECONDS,
) -> list[dict[str, Any]]:
    """Build complete continuous speech blocks before applying a duration target.

    ``max_seconds`` is kept for API compatibility, but it is no longer a hard
    merge limit. Duration is handled afterwards by sentence-aware redécoupage.
    """
    del max_seconds
    result: list[dict[str, Any]] = []
    for segment in segments:
        copied = normalise_oral_markers_segment(deepcopy(segment))
        if result:
            previous = result[-1]
            can_merge = (
                _same_discursive_context(previous, copied)
                and is_safe_for_auto_merge(previous)
                and is_safe_for_auto_merge(copied)
            )
            if can_merge:
                copied = strip_redundant_initial_pause_longue_from_segment(
                    copied,
                    reason="pause_longue_initiale_supprimee_fusion_meme_locuteur",
                )
                result[-1] = merge_segment_dicts(
                    previous,
                    copied,
                    reason="fusion_bloc_continu_meme_locuteur",
                )
                continue
        result.append(copied)
    return renumber_segments(result)


_SENTENCE_END_RE = re.compile(r"""[.!?…]+["'»”’)\]]*(?:\s*〔[^〕]+〕)*(?=\s+|$)""")
_CLAUSE_END_RE = re.compile(r'[;:](?=\s+|$)')
_COMMA_END_RE = re.compile(r',(?=\s+|$)')


def _candidate_positions(pattern: re.Pattern[str], text: str) -> list[int]:
    return [match.end() for match in pattern.finditer(text) if 0 < match.end() < len(text)]


def _choose_sentence_split_position(
    text: str,
    remaining_duration: float,
    desired_duration: float,
    parts_left: int,
) -> int | None:
    """Choose a readable boundary close to the desired temporal position."""
    if len(text) < 2 or remaining_duration <= 0 or parts_left <= 1:
        return None

    target_position = len(text) * desired_duration / remaining_duration
    min_current = max(20.0, desired_duration - 20.0)
    max_current = min(90.0, desired_duration + 20.0)

    # Preserve enough material for the remaining parts.
    min_remainder_total = 20.0 * (parts_left - 1)
    max_current = min(max_current, remaining_duration - min_remainder_total)
    if max_current <= 5:
        return None

    min_position = len(text) * min_current / remaining_duration
    max_position = len(text) * max_current / remaining_duration

    def choose(pattern: re.Pattern[str]) -> int | None:
        candidates = _candidate_positions(pattern, text)
        inside = [pos for pos in candidates if min_position <= pos <= max_position]
        if inside:
            return min(inside, key=lambda pos: abs(pos - target_position))

        # If no boundary falls in the preferred window, still favour a complete
        # sentence, provided the remainder is not reduced to a tiny fragment.
        admissible = []
        for pos in candidates:
            seconds = remaining_duration * pos / len(text)
            remainder = remaining_duration - seconds
            if seconds >= 15.0 and remainder >= min_remainder_total:
                admissible.append(pos)
        if admissible:
            return min(admissible, key=lambda pos: abs(pos - target_position))
        return None

    for pattern in (_SENTENCE_END_RE, _CLAUSE_END_RE, _COMMA_END_RE):
        position = choose(pattern)
        if position is not None:
            return position

    spaces = [m.end() for m in re.finditer(r"\s+", text) if min_position <= m.end() <= max_position]
    if spaces:
        return min(spaces, key=lambda pos: abs(pos - target_position))
    return None


def _split_text_by_offsets(text: str, offsets: list[int]) -> list[str]:
    parts: list[str] = []
    start = 0
    for end in offsets:
        parts.append(text[start:end].strip())
        start = end
    parts.append(text[start:].strip())
    return parts


def _split_other_field_by_ratios(text: str, ratios: list[float]) -> list[str]:
    """Split a parallel text field approximately at the same relative positions."""
    value = str(text or "")
    if not ratios:
        return [value.strip()]
    offsets: list[int] = []
    previous = 0
    for ratio in ratios:
        target = max(previous + 1, min(len(value) - 1, int(round(len(value) * ratio))))
        candidates = [
            match.end()
            for match in re.finditer(r"""(?:[.!?…]+["'»”’)\]]*(?:\s*〔[^〕]+〕)*|[;:,])?\s+""", value)
            if previous < match.end() < len(value)
        ]
        if candidates:
            target = min(candidates, key=lambda pos: abs(pos - target))
        offsets.append(target)
        previous = target
    return _split_text_by_offsets(value, offsets)


def split_long_speech_blocks(
    segments: list[dict[str, Any]],
    target_seconds: float = TARGET_SEGMENT_SECONDS,
    max_seconds: float = MAX_SENTENCE_SEGMENT_SECONDS,
) -> list[dict[str, Any]]:
    """Redécouper les longs tours près d'une minute, à des fins de phrase.

    The continuous turn is built first; only then is the duration target applied.
    Internal timestamps are estimated proportionally to the text and explicitly
    marked as such.
    """
    result: list[dict[str, Any]] = []
    for segment in segments:
        copied = deepcopy(segment)
        duration = segment_duration(copied)
        text = representative_text(copied).strip()
        if (
            copied.get("is_info")
            or not is_safe_for_auto_merge(copied)
            or duration is None
            or duration <= max_seconds
            or len(text) < 2
        ):
            result.append(copied)
            continue

        # Choose a balanced number of parts. The average duration stays close to
        # 60 s while any block longer than 75 s is guaranteed to be split.
        part_count = max(2, int(duration / target_seconds + 0.5))
        part_count = max(part_count, int((duration + max_seconds - 1e-9) // max_seconds))

        remaining_text = text
        remaining_duration = duration
        offsets: list[int] = []
        absolute_offset = 0
        boundaries_seconds: list[float] = []
        parts_left = part_count

        while parts_left > 1 and remaining_text:
            desired = remaining_duration / parts_left
            local_position = _choose_sentence_split_position(
                remaining_text,
                remaining_duration,
                desired,
                parts_left,
            )
            if local_position is None:
                break
            local_seconds = remaining_duration * local_position / len(remaining_text)
            tail = remaining_text[local_position:]
            stripped_chars = len(tail) - len(tail.lstrip())
            absolute_offset += local_position + stripped_chars
            offsets.append(absolute_offset)
            boundaries_seconds.append(duration - remaining_duration + local_seconds)
            remaining_text = tail.lstrip()
            remaining_duration -= local_seconds
            parts_left -= 1

        if not offsets:
            result.append(copied)
            continue

        main_parts = _split_text_by_offsets(text, offsets)
        # Avoid empty or near-empty fragments caused by unusual punctuation.
        if len(main_parts) < 2 or any(not part for part in main_parts):
            result.append(copied)
            continue

        ratios = [offset / len(text) for offset in offsets]
        field_parts: dict[str, list[str]] = {}
        for field in TEXT_FIELDS:
            if field not in copied:
                continue
            value = str(copied.get(field) or "")
            if value == text:
                field_parts[field] = main_parts
            else:
                field_parts[field] = _split_other_field_by_ratios(value, ratios)

        start_seconds = parse_time_seconds(copied.get("start"))
        end_seconds = parse_time_seconds(copied.get("end"))
        if start_seconds is None or end_seconds is None:
            result.append(copied)
            continue

        time_points = [start_seconds] + [start_seconds + delta for delta in boundaries_seconds] + [end_seconds]
        parent_id = str(copied.get("id") or "segment")
        for index, part in enumerate(main_parts):
            new_segment = deepcopy(copied)
            new_segment["id"] = f"{parent_id}_p{index + 1:02d}"
            new_segment["segment_parent_id"] = parent_id
            new_segment["start"] = format_time_seconds(time_points[index])
            new_segment["end"] = format_time_seconds(time_points[index + 1])
            new_segment["timestamp_estime"] = True
            for field, values in field_parts.items():
                if index < len(values):
                    new_segment[field] = values[index]
            if "texte" not in field_parts:
                new_segment["texte"] = part
            new_segment.setdefault("normalisation_segments", []).append(
                "redecoupage_auto_fin_de_phrase_environ_60s"
            )
            result.append(normalise_oral_markers_segment(new_segment))

    return renumber_segments(result)

def normalise_all_oral_markers(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return renumber_segments([normalise_oral_markers_segment(s) for s in segments])


def normalise_segments_before_processing(
    segments: list[dict[str, Any]],
    short_info_threshold: float = SHORT_INFO_THRESHOLD_SECONDS,
    max_merged_duration: float = AUTO_MERGE_MAX_SECONDS,
) -> list[dict[str, Any]]:
    # 1) simplifier ou intégrer les gaps INFO ;
    # 2) dédupliquer les hésitations de part et d'autre d'un court INFO ;
    # 3) rattacher uniquement la ponctuation terminale clairement mal placée ;
    # 4) réparer les mots coupés et les phrases manifestement incomplètes ;
    # 5) fusionner le tour continu sans limite dure ;
    # 6) redécouper autour d'une minute à une fin de phrase complète.
    segments = normalise_info_gap_segments(segments, short_info_threshold, max_merged_duration)
    segments = deduplicate_weak_markers_across_short_info(segments)
    segments = repair_misplaced_leading_punctuation(segments)
    segments = auto_repair_syntaxic_boundaries(segments, max_merged_duration)
    segments = merge_adjacent_same_speaker_segments(segments, max_merged_duration)
    segments = auto_repair_syntaxic_boundaries(segments, max_merged_duration)
    segments = split_long_speech_blocks(
        segments,
        target_seconds=max_merged_duration,
        max_seconds=MAX_SENTENCE_SEGMENT_SECONDS,
    )
    segments = normalise_all_oral_markers(segments)
    return renumber_segments(segments)


def smooth_themes(document: dict[str, Any]) -> None:
    previous_theme: str | None = None
    current_section_theme: str | None = None
    for segment in document.get("segments", []):
        if segment.get("is_info"):
            continue
        enrich = segment.get("enrichissement")
        if not isinstance(enrich, dict):
            continue
        raw_theme = str(enrich.get("theme") or "").strip()
        raw_theme_norm = raw_theme.lower()
        rupture = enrich.get("rupture_thematique_avant") is True
        if not raw_theme or raw_theme_norm in {"general", "général", "incertain", "inconnu", "thème général"}:
            raw_theme = previous_theme or "incertain"
        elif previous_theme and not rupture:
            raw_theme = previous_theme
        enrich["theme"] = raw_theme
        if rupture or current_section_theme is None:
            current_section_theme = raw_theme
        enrich["theme_section"] = current_section_theme or raw_theme
        previous_theme = raw_theme



def suggest_sentence_split(text: str) -> tuple[str, str]:
    """Suggest a split near the middle while preferring complete sentences.

    Priority: paragraph/sentence boundary, then clause punctuation, then comma,
    and only then an ordinary whitespace near the middle.
    """
    value = str(text or "").strip()
    if len(value) < 2:
        return value, ""
    midpoint = len(value) / 2
    lower_bound = max(1, int(len(value) * 0.18))
    upper_bound = min(len(value) - 1, int(len(value) * 0.82))

    def choose(pattern: str) -> int | None:
        candidates: list[int] = []
        for match in re.finditer(pattern, value, flags=re.MULTILINE):
            pos = match.end()
            if lower_bound <= pos <= upper_bound:
                candidates.append(pos)
        if not candidates:
            return None
        return min(candidates, key=lambda pos: abs(pos - midpoint))

    # Complete sentence or paragraph first. Avoid using the final punctuation.
    position = choose(r"(?:[.!?…]+[\"'»”’\)\]]*\s+|\n\s*\n+)")
    if position is None:
        position = choose(r"[;:]\s+")
    if position is None:
        position = choose(r",\s+")
    if position is None:
        spaces = [m.end() for m in re.finditer(r"\s+", value) if lower_bound <= m.end() <= upper_bound]
        position = min(spaces, key=lambda pos: abs(pos - midpoint)) if spaces else int(midpoint)

    part1 = value[:position].strip()
    part2 = value[position:].strip()
    if not part1 or not part2:
        fallback = value.find(" ", max(1, int(midpoint)))
        if fallback == -1:
            fallback = value.rfind(" ", 0, int(midpoint))
        if fallback == -1:
            return value, ""
        part1, part2 = value[:fallback].strip(), value[fallback:].strip()
    return part1, part2
