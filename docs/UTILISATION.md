# Utilisation

## Traitement automatique

1. Charger un fichier Markdown.
2. Lancer le traitement.
3. Télécharger les fichiers générés.
4. Ouvrir dans l'éditeur seulement si une validation humaine est nécessaire.

## Éditeur

Pour reprendre une édition complète, charger de préférence `processed.json`. Ce fichier conserve le texte original, la correction automatique, la version actuelle et les traces de validation. Un Markdown peut être rouvert pour modifier son contenu visible, mais il ne permet pas de restaurer l’historique du diff.

1. Sélectionner un passage à gauche.
2. Dans **Texte et correction**, utiliser l’interrupteur **Utiliser la version actuelle** : activé, les champs affichent la correction automatique ou humaine ; désactivé, ils affichent le texte original.
3. Modifier le texte si nécessaire, puis cliquer sur **Enregistrer**. Le diff original → version actuelle et les champs de **Découpage/fusion** sont resynchronisés après l’enregistrement, pas à chaque frappe.
4. Dans **Annotations**, modifier le locuteur, l’acte de dialogue, la relation de réponse, le thème, la rupture thématique ou le second degré, puis cliquer sur le même bouton **Enregistrer**. Le texte et toutes les annotations du passage sont sauvegardés ensemble.
5. Dans **Découpage/fusion**, fusionner deux segments voisins, découper manuellement un segment ou réparer une frontière entre deux locuteurs. 

## Locuteurs

Associer `L1`, `L2`, etc. à un nom, rôle ou pseudonyme. Les exports lisibles affichent le nom choisi ; les codes restent dans le JSON pour la traçabilité.

## Glossaire

Ajouter une nouvelle entrée directement dans le tableau. Les champs utiles sont : forme validée, abréviation, type, commentaire et utiliser. Les variantes ASR restent internes.

## Mémoire locale

La mémoire affiche les corrections réutilisables sous forme lisible : avant → après, type, occurrences et statut actif. On peut sauvegarder, supprimer les lignes cochées, vider la mémoire ou télécharger le JSONL.

## Exports

Le CSV est simplifié pour l'analyse et utilise une virgule comme séparateur afin d'éviter que tout apparaisse dans une seule colonne. Le JSON complet conserve les détails techniques. Le bouton **Télécharger tous les fichiers (.zip)** regroupe les exports courants dans une seule archive. Le fichier **Validations humaines JSONL** contient uniquement les opérations du document actuellement ouvert ; aucun journal global commun à plusieurs transcriptions n’est créé.


## Réouverture des fichiers

Le format recommandé pour reprendre une édition est `processed.json`, car il conserve le texte original, la correction automatique, la version actuelle et les traces. Un Markdown exporté peut aussi être rechargé : ses annotations visibles sont restaurées, mais l’historique des corrections et le diff avant/après ne peuvent pas être reconstruits.
