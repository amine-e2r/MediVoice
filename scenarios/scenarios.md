# Colonnes de `scenarios.jsonl`

Une ligne JSON par script (60 lignes, 45 patients fictifs), encodée en UTF-8.

| Colonne | Signification | Valeurs |
|---|---|---|
| `scenario_id` | Identifiant unique du script : patient + langue | `p01_fr`, `p06_fr`... |
| `patient_id` | Identifiant du patient | `p01` à `p45` |
| `commun` | `true` si le patient existe dans les 4 langues | `true` (`p01` à `p05`), `false` |
| `split` | Découpage | `val` (20), `test` (40) |
| `language` | Langue du script | `fr`, `en`, `es`, `it` |
| `sexe` | Sexe de la voix à synthétiser (le sexe de la fiche d'identité vient de la carte) | `F`, `M` |
| `famille` | Famille du motif | `thorax`, `respiration`, `ventre`, `neurologie`, `traumatisme`, `allergie`, `fièvre`, `urinaire`, `peau`, `malaise` |
| `style` | Façon de parler | `claire`, `désordonnée`, `hésitante` |
| `text_source` | Texte lu par la voix, référence pour l'ASR | dans la langue du patient |
| `text_fr` | Traduction française de référence | identique à `text_source` si `fr` |
| `sheet_gold` | Fiche attendue (vérité terrain) | objet, voir ci-dessous |
| `generator` | Modèle qui a rédigé le script | `claude-opus-5-5` |
| `relu` | Script et fiche relus par un humain | `false`, à passer à `true` |

## Contenu de `sheet_gold`

Textes en français.

| Champ | Signification | Valeurs |
|---|---|---|
| `langue` | Langue du patient | `fr`, `en`, `es`, `it` |
| `motif` | Raison de la venue, décrite sans diagnostic | texte court |
| `symptomes` | Symptômes évoqués, sans les symptômes niés (« pas de fièvre ») | liste de 2 à 4 textes |
| `douleur` | Intensité chiffrée ; si plusieurs chiffres, celui de la douleur principale (pas le maximum au toucher ou au mouvement) | 0 à 10, ou `null` (non évoquée ou sans chiffre) |
| `allergies` | Allergies dites par le patient, jamais déduites | liste, `[]` ou `null` |
| `traitements` | Traitements en cours ou pris récemment, même par erreur | liste, `[]` ou `null` |
| `niveau_french` | Niveau d'urgence FRENCH, **à valider** avec la grille officielle ; le discours seul ne suffit pas toujours à le déterminer | `2`, `3A`, `3B`, `4`, `5` (texte) |

**`[]`** : le patient dit explicitement « aucun ». **`null`** : il n'en parle pas.

`identite` (nom, prénom, date de naissance, âge) et `resume` font partie de la fiche finale mais pas de ce fichier : l'identité vient uniquement de la pièce d'identité, et le résumé n'a pas de référence. Dans le pipeline, `langue` et `text_fr` sont la référence de l'étape 1 (`Discours`), et les autres champs de `sheet_gold` celle de l'étape 3 (`FicheMedicale`, sans `resume`).
