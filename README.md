# LLM-assisted transcript post-correction & enrichment

**Research internship · Phase 2 · Université de Tours / LIFAT & Usetech’Lab · 2026**

Python / Streamlit · Qwen · Gemma · ILaaS · Human-in-the-loop validation

A local application for post-processing timestamped, speaker-labelled French interview transcripts. It proposes conservative text corrections, enriches discourse metadata, and lets reviewers verify and edit the result without losing the original text.

The research workflow has two complementary stages:

| Stage | Purpose |
| --- | --- |
| [Phase 1 — Diarization & transcription](https://github.com/huangxu-hub/speaker-diarization-transcription) | Segment audio by speaker and align automatic transcription |
| **Phase 2 — LLM post-correction** (this repository) | Correct transcription errors, enrich discourse annotations, support human review and export |

## Processing architecture

```mermaid
flowchart LR
    A["Timestamped Markdown"] --> B["Normalize speaker segments"]
    B --> C["Glossary & local correction memory"]
    C --> D["Text correction"]
    D --> E["Validation guards"]
    E --> F["Discourse enrichment"]
    F --> G["Human editor"]
    G --> H["JSON / Markdown / HTML / CSV"]
```

- **Segment normalization:** merge continuous speech turns, repair boundary fragments and split long passages near sentence boundaries.
- **Conservative correction:** preserve oral markers, hesitations and validated abbreviations; reject empty, truncated or malformed model output.
- **Discourse enrichment:** dialogue acts, question–answer relations, stable themes and potential segmentation alerts.
- **Human review:** compare original and current text with highlighted differences, edit annotations and speaker labels, merge/split segments, and record decisions.
- **Export:** readable Markdown, highlighted HTML, CSV, full JSON, correction/validation JSONL, and a ZIP bundle from the editor.

## Quick start

Python 3 with the dependencies in `requirements.txt`.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the offline pipeline on a fictional dialogue without API credentials:

```bash
python scripts/process_transcript.py examples/synthetic_interview.md --out outputs/demo --no-llm
python -m unittest discover -s tests -v
```

To use the interactive French-language interface:

```bash
python -m streamlit run app.py
```

For remote LLM processing, copy `.env.example` to `.env` and configure an authorized ILaaS key and available model IDs. The historical defaults were:

| Role | Model |
| --- | --- |
| Post-correction | `qwen-3.6-35b-instruct` |
| Discourse enrichment | `gemma-4-31b` |

Model availability and endpoint access depend on the service. Run only on data you are authorized to transmit to the configured endpoint.

## Repository layout

| Path | Contents |
| --- | --- |
| `app.py` | Streamlit editor, processing, glossary and validation workflow |
| `scripts/` | Command-line processing and installation check |
| `src/` | Parser, normalization, model client, prompts, guards, glossary, memory and exporters |
| `examples/` | Synthetic dialogue; no actual interview material |
| `tests/` | Offline smoke tests for parsing, guards, escaping and exports |
| `docs/` | Original French usage, architecture and privacy documentation |

## Verification & limitations

The public release was checked with Python syntax compilation, four passing offline tests, and a complete rule-only CLI run on the synthetic example (five export files generated). The live ILaaS inference path and Streamlit interface were not executed during this publication check. The example is not an evaluation dataset; no new model performance results are claimed.

## Project provenance & data protection

This is the second phase of a collaborative M1 research internship project by Huang Xu and Zhihao Guo. The historical post-correction application source was supplied by collaborator [Zhihao Guo](https://github.com/zhihao-guo) from the original project archive. The publication preserves its application and processing code; this README, a synthetic example, and offline smoke tests were added for reproducibility. The original French README is preserved under [docs/README_ORIGINAL.md](docs/README_ORIGINAL.md).

No real interview data, local correction memory, local glossary file, API secrets, generated private outputs or bundled virtual environment are included. The code creates local glossary and memory files when needed. Public visibility is not an open-source license grant.

## Documentation (FR)

- [Architecture du pipeline](docs/ARCHITECTURE.md)
- [Utilisation et édition](docs/UTILISATION.md)
- [Protection des données confidentielles](docs/DONNEES_CONFIDENTIELLES.md)
- [README original](docs/README_ORIGINAL.md)
