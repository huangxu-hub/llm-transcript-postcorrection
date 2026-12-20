"""Quick local import check."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.parser import parse_markdown_transcript
from src.pipeline import process_document

sample = """
# Test

### 00:00:00.00 --> 00:00:02.00 | L1

Bonjour, pouvez-vous vous présenter ?

### 00:00:02.00 --> 00:00:05.00 | L2

Oui, je suis coordinatrice.〔hésitation possible〕
""".strip()

_, segments = parse_markdown_transcript(sample)
assert len(segments) == 2

document = process_document(sample, source_name="check.md", use_llm=False)
assert len(document["segments"]) == 2

print("Installation locale OK.")
