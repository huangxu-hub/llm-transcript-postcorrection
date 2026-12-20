"""Command-line processing of one Markdown transcript."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from src.config import load_settings
from src.exporters import (
    export_corrections_jsonl,
    export_full_json,
    export_highlight_html,
    export_readable_markdown,
    export_segments_csv,
)
from src.pipeline import process_document


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-correction et enrichissement automatique d'une transcription Markdown.")
    parser.add_argument("input", help="Fichier Markdown de transcription")
    parser.add_argument("--out", default="outputs/run", help="Dossier de sortie")
    parser.add_argument("--no-llm", action="store_true", help="Désactiver ILaaS et utiliser seulement les règles locales")
    args = parser.parse_args()

    load_dotenv()
    settings = load_settings()

    input_path = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    markdown_text = input_path.read_text(encoding="utf-8")

    def progress(i: int, total: int, segment: dict) -> None:
        print(f"[{i}/{total}] {segment['start']} -> {segment['end']} | {segment['locuteur']}")

    document = process_document(
        markdown_text=markdown_text,
        source_name=input_path.name,
        use_llm=not args.no_llm,
        model_correction=settings.model_correction,
        model_enrichissement=settings.model_enrichissement,
        llm_correction_mode="relevant_only",
        enrichissement_mode="all",
        max_segments=None,
        progress_callback=progress,
    )

    (out_dir / "processed.json").write_text(export_full_json(document), encoding="utf-8")
    (out_dir / "transcription_corrigee.md").write_text(export_readable_markdown(document), encoding="utf-8")
    (out_dir / "transcription_surlignee.html").write_text(export_highlight_html(document), encoding="utf-8")
    (out_dir / "corrections_auto.jsonl").write_text(export_corrections_jsonl(document), encoding="utf-8")
    (out_dir / "segments.csv").write_text(export_segments_csv(document), encoding="utf-8-sig")

    print(f"Exports écrits dans : {out_dir.resolve()}")


if __name__ == "__main__":
    main()
