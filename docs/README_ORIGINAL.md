# Post-correction de transcriptions

Application locale pour corriger, enrichir et valider des transcriptions Markdown d'entretiens.

Le projet utilise un pipeline unique avec deux entrées :

- **script automatique** : utile pour un dossier cloud surveillé ;
- **interface graphique** : utile pour vérifier, modifier et exporter le résultat.

## Installation Windows

Depuis le dossier du projet :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Configuration ILaaS

Copier `.env.example` en `.env` :

```powershell
copy .env.example .env
notepad .env
```

Renseigner :

```text
ILAAS_API_KEY=...
ILAAS_BASE_URL=https://llm.ilaas.fr/v1
MODEL_CORRECTION=qwen-3.6-35b-instruct
MODEL_ENRICHISSEMENT=gemma-4-31b
```

## Lancer l'application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless false
```

Ou double-cliquer sur :

```text
run_app_windows.bat
```

## Utilisation rapide

1. Ouvrir **Traitement automatique**.
2. Charger une transcription Markdown.
3. Cliquer sur **Lancer le traitement automatique**.
4. Télécharger les fichiers générés.
5. Aller dans **Éditeur / validation** pour vérifier ou modifier.

## Utilisation en script / cloud

Le script peut être lancé automatiquement lorsqu'un fichier Markdown est déposé dans un dossier surveillé :

```powershell
.\.venv\Scripts\python.exe scripts\process_transcript.py private_data\transcription.md --out outputs\transcription_corrigee
```

Test local sans ILaaS :

```powershell
.\.venv\Scripts\python.exe scripts\process_transcript.py private_data\transcription.md --out outputs\test_local --no-llm
```

## Interface

- **Éditeur / validation** : choisir un segment, comparer original/corrigé, modifier le texte, le locuteur et les annotations, fusionner ou découper un segment si nécessaire, puis enregistrer une décision.
- **Locuteurs** : remplacer `L1`, `L2`, etc. par un nom, un rôle ou un pseudonyme. Dans les exports lisibles, seul le nom choisi est affiché.
- **Glossaire local** : ajouter ou modifier directement des lignes dans le tableau.
- **Mémoire locale** : consulter les corrections réutilisables, les désactiver, les supprimer ou les exporter.

## Exports

- `transcription_corrigee.md` : version lisible.
- `transcription_surlignee.html` : corrections visibles en rouge/vert.
- `segments.csv` : tableau simplifié avec colonnes séparées et encodage UTF-8 BOM.
- `processed.json` : structure complète avec toutes les traces techniques.
- `corrections_auto.jsonl` : propositions automatiques.
- `*_validations_humaines.jsonl` : décisions humaines du document courant, exportées à la demande depuis l’éditeur.
- `*_exports.zip` : archive téléchargeable regroupant tous les exports disponibles dans l'interface.

Dossiers locaux recommandés :

```text
private_data/
outputs/
```
