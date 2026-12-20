"""Offline smoke tests using only synthetic text and temporary local data."""
import json
import tempfile
import unittest
from pathlib import Path

from src.diff_utils import diff_html
from src.exporters import export_full_json, export_readable_markdown, export_highlight_html, export_segments_csv
from src.guards import guard_or_fallback
from src.parser import parse_markdown_transcript
from src.pipeline import process_document

SAMPLE = (Path(__file__).resolve().parents[1] / "examples" / "synthetic_interview.md").read_text(encoding="utf-8")


class OfflineTests(unittest.TestCase):
    def test_parse_speaker_segments(self):
        _, segments = parse_markdown_transcript(SAMPLE)
        self.assertEqual([s.locuteur for s in segments], ["L1", "L2", "L1"])

    def test_preserve_oral_markers(self):
        original = "Oui, je commence par lire mes notes.〔hésitation possible〕"
        text, reasons, fallback = guard_or_fallback(original, "Oui, je commence par lire mes notes.")
        self.assertTrue(fallback)
        self.assertEqual(text, original)
        self.assertIn("marqueurs_oraux_modifies", reasons)

    def test_diff_escapes_html(self):
        self.assertIn("&lt;script&gt;", diff_html("<script>", "bonjour"))

    def test_rule_pipeline_and_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = process_document(SAMPLE, source_name="synthetic.md",
                                   glossary_path=Path(tmp) / "glossary.json",
                                   memory_path=Path(tmp) / "memory.jsonl", use_llm=False)
            self.assertEqual(len(doc["segments"]), 3)
            self.assertEqual(len(json.loads(export_full_json(doc))["segments"]), 3)
            self.assertIn("notes", export_readable_markdown(doc))
            self.assertIn("notes", export_highlight_html(doc))
            self.assertTrue(export_segments_csv(doc).strip())


if __name__ == "__main__":
    unittest.main()
