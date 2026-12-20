"""HTML diff utilities for highlighting corrections."""
from __future__ import annotations

import difflib
import html


def word_tokens(text: str) -> list[str]:
    # Keep whitespace with tokens to preserve readability.
    import re
    return re.findall(r"\S+\s*|\s+", text or "")


def diff_html(original: str, corrected: str) -> str:
    """Return an inline before/after diff for human validation.

    Replaced text is shown as: red original -> green correction, which is
    closer to the presentation used in the defence prototype.
    """
    original_tokens = word_tokens(original)
    corrected_tokens = word_tokens(corrected)
    matcher = difflib.SequenceMatcher(None, original_tokens, corrected_tokens)
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            parts.append(html.escape("".join(corrected_tokens[j1:j2])))
        elif tag == "insert":
            parts.append(
                '<mark class="ins" title="ajout">'
                + html.escape("".join(corrected_tokens[j1:j2]))
                + '</mark>'
            )
        elif tag == "delete":
            before = html.escape("".join(original_tokens[i1:i2]))
            parts.append(f'<mark class="del_text" title="supprimé">{before}</mark>')
        elif tag == "replace":
            before = html.escape("".join(original_tokens[i1:i2]))
            after = html.escape("".join(corrected_tokens[j1:j2]))
            parts.append(
                f'<mark class="del_text" title="avant">{before}</mark>'
                f'<span class="arrow">→</span>'
                f'<mark class="ins" title="après">{after}</mark>'
            )
    return "".join(parts)


def css() -> str:
    return """
<style>
body { font-family: Arial, sans-serif; line-height: 1.5; margin: 2rem; }
.segment { border-bottom: 1px solid #ddd; padding: 1rem 0; }
.meta { color: #555; font-size: 0.9rem; }
.text { white-space: pre-wrap; }
mark.ins { background: #d7ffd7; color: #146c2e; padding: 0 0.12rem; border-radius: 0.18rem; }
mark.rep { background: #d7ffd7; color: #146c2e; padding: 0 0.12rem; border-radius: 0.18rem; }
mark.del_text { background: #ffd9d9; color: #9b1c1c; text-decoration: line-through; padding: 0 0.12rem; border-radius: 0.18rem; }
.arrow { color: #777; margin: 0 0.18rem; }
.del { border-bottom: 2px dotted #d66; }
.annotation { color: #444; background: #f6f6f6; padding: 0.4rem; border-left: 3px solid #aaa; }
.warning { color: #7a3e00; }
</style>
""".strip()
