# Splits de Medivoice

| Données | Fichiers |
|---|---|
| [Pièces d'identité](#pièces-didentité) | `id_split.json`, `id_gold.jsonl` |
| [Voix](#voix) | `voix_manifest.jsonl` |

## Pièces d'identité

Fichiers générés par [split_identite.ipynb](../split_identite.ipynb) à partir de MIDV-2020 (modèles originaux, 1 000 documents). Ne pas les modifier à la main.

| Fichier | Contenu |
|---|---|
| [id_split.json](id_split.json) | Quel document est dans quel ensemble |
| [id_gold.jsonl](id_gold.jsonl) | Réponse attendue pour chaque document |

Un document est identifié par `type/numéro`, par exemple `alb_id/00`.

### Les ensembles

| Ensemble | Documents | Par type | Usage |
|---|---|---|---|
| `val` | 60 | 3 F + 3 M | Régler le prompt, les exemples, le choix du modèle |
| `test` | 200 | 10 F + 10 M | Mesure finale, configuration figée |
| `reserve` | 733 | 71 à 74 | Inutilisée, ou train en cas de fine-tuning |
| `exclus` | 7 | 0 à 3 | Documents anormaux, à ne pas utiliser |

Les exemples donnés dans le prompt ne doivent jamais venir de `test`. S'ils viennent de `val`, les retirer du score de validation.

### `id_split.json`

Un seul objet JSON :

| Clé | Contenu |
|---|---|
| `source` | Origine des images |
| `seed` | Graine du tirage (42) |
| `par_type_et_sexe` | Nombre de documents tirés par type et par sexe, en val et en test |
| `splits` | Liste des identifiants de chaque ensemble : `val`, `test`, `reserve`, `exclus` |
| `raisons_exclusion` | Pour chaque document exclu, la liste des motifs |

### `id_gold.jsonl`

Un objet JSON **par ligne**, pour les 1 000 documents (exclus compris : filtrer sur `split`).

| Champ | Contenu | Exemple |
|---|---|---|
| `doc_id` | Identifiant | `alb_id/00` |
| `split` | Ensemble | `val`, `test`, `reserve` ou `exclus` |
| `type` | Type de document | `alb_id` |
| `sexe` | `F` ou `M` | `M` |
| `image` | Chemin de l'image, relatif à `data/id/` | `images/alb_id/00.jpg` |
| `gold` | Réponse attendue : `nom`, `prenom`, `date_naissance` | voir ci-dessous |

```json
{"nom": "Agani", "prenom": "Adnan", "date_naissance": "1991-11-20"}
```

Règles suivies pour `gold` :

- **Date** : format ISO `AAAA-MM-JJ`. Sur les passeports grecs, l'année n'a que deux chiffres : au-delà de 26 elle est lue 19xx, sinon 20xx.
- **Grèce et Azerbaïdjan** : nom et prénom dans la version latine imprimée, reprise telle quelle (par exemple `DIL` pour `ADIL`).
- **Russie** : nom et prénom en cyrillique, sans le patronyme.
- **Espagne** : `nom` réunit les deux noms de famille.
- **Casse et accents** : conservés tels qu'annotés.
- **Âge** : absent, à calculer dans l'évaluation à une date de référence fixe.

### Utilisation

Depuis la racine du projet, avec les images dans `data/id/` (non versionnées) :

```python
import json
from pathlib import Path

lignes = Path("splits/id_gold.jsonl").read_text(encoding="utf-8").splitlines()
val = [d for d in map(json.loads, lignes) if d["split"] == "val"]

for d in val:
    image = Path("data/id") / d["image"]
    attendu = d["gold"]
```

### Régénérer

Relancer le notebook redonne les mêmes fichiers. Si le résultat diffère d'un fichier existant, il s'arrête sans l'écraser : supprimer ce fichier pour changer volontairement de split. Les scores obtenus avant et après ne sont alors plus comparables.

## Voix

[voix_manifest.jsonl](voix_manifest.jsonl) est une copie de `data/voix_synthetiques/manifest.jsonl`, généré par [voix_synthetiques.ipynb](../voix_synthetiques.ipynb). Le split n'est pas tiré au sort : il est fixé dans les scénarios.

### Les ensembles de voix

| Ensemble | Audios | Patients | Par langue | Voix XTTS |
|---|---|---|---|---|
| `val` | 20 | 20 uniques | 5 | Claribel Dervla (F), Andrew Chipper (H) |
| `test` | 40 | 20 uniques + 5 communs | 10 | Ana Florence (F), Damien Black (H) |

- Aucun patient et aucune voix ne sont partagés entre val et test.
- Par langue, chaque niveau FRENCH (2, 3A, 3B, 4, 5) compte 1 audio en val et 2 en test.
- Les patients communs (`p01` à `p05`) sont dits dans les quatre langues. Leurs 20 audios ne sont pas indépendants : présenter les scores « uniques » et « communs » séparément.
- Pas de réserve ni de train. Les voix naturelles ne sont pas encore dans ce fichier ; elles iront en test.

### `voix_manifest.jsonl`

Un objet JSON **par ligne**, pour les 60 audios.

| Champ | Contenu | Exemple |
|---|---|---|
| `audio_id` | Identifiant de l'audio | `p01_fr` |
| `scenario_id` | Scénario lu, clé vers `scenarios.jsonl` | `p01_fr` |
| `patient_id` | Patient fictif | `p01` |
| `path` | Fichier audio, relatif à `data/voix_synthetiques/` | `p01_fr.wav` |
| `type` | Origine de la voix | `synth` |
| `tts` | Modèle de synthèse | `xtts_v2` |
| `duration_s` | Durée en secondes | `23.23` |
| `text_ref` | Texte lu, référence pour l'ASR | « Bonjour, j'ai très mal… » |
| `speaker_id` | Voix XTTS | `Damien Black` |
| `seed` | Graine de la synthèse | `42` |
| `split` | Ensemble | `val` ou `test` |
| `language` | Langue parlée | `fr`, `en`, `es` ou `it` |

La traduction de référence (`text_fr`) et la fiche attendue (`sheet_gold`) n'y sont pas : elles sont dans [scenarios.jsonl](../scenarios/scenarios.jsonl), à joindre par `scenario_id`.

### Utilisation des voix

```python
import json
from pathlib import Path


def lire(chemin):
    return [json.loads(l) for l in Path(chemin).read_text(encoding="utf-8").splitlines()]


scenarios = {s["scenario_id"]: s for s in lire("scenarios/scenarios.jsonl")}
val = [v for v in lire("splits/voix_manifest.jsonl") if v["split"] == "val"]

for v in val:
    audio = Path("data/voix_synthetiques") / v["path"]
    texte = v["text_ref"]                                 # ASR
    francais = scenarios[v["scenario_id"]]["text_fr"]     # traduction
    fiche = scenarios[v["scenario_id"]]["sheet_gold"]     # fiche
```

### Mettre à jour

La copie ne suit pas l'original : recopier le manifeste si des audios sont régénérés.
