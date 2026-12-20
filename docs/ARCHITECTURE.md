# Architecture

Le projet repose sur un pipeline commun :

```text
Transcription Markdown
  -> normalisation des segments
     (fusion des tours continus, puis redécoupage à une fin de phrase près de 60 s)
  -> post-correction textuelle
  -> enrichissement discursif
  -> exports
```

Deux points d'entrée utilisent ce pipeline :

- `scripts/process_transcript.py` : traitement automatique, adapté à un déclenchement cloud.
- `app.py` : interface Streamlit pour validation humaine.

Le format principal de lecture reste Markdown. Pour reprendre une édition complète, `processed.json` est le format recommandé : il conserve le texte original, la correction automatique, la version actuelle, les annotations et les traces de validation.
