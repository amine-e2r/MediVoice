# Split des pièces d'identité

Fichiers générés par [split_identite.ipynb](../split_identite.ipynb) à partir de MIDV-2020 (modèles originaux, 1 000 documents). Ne pas les modifier à la main.

| Fichier | Contenu |
|---|---|
| [id_split.json](id_split.json) | Quel document est dans quel ensemble |
| [id_gold.jsonl](id_gold.jsonl) | Réponse attendue pour chaque document |

Un document est identifié par `type/numéro`, par exemple `alb_id/00`.

## Les ensembles

| Ensemble | Documents | Par type | Usage |
|---|---|---|---|
| `val` | 60 | 3 F + 3 M | Régler le prompt, les exemples, le choix du modèle |
| `test` | 200 | 10 F + 10 M | Mesure finale, configuration figée |
| `reserve` | 733 | 71 à 74 | Inutilisée, ou train en cas de fine-tuning |
| `exclus` | 7 | 0 à 3 | Documents anormaux, à ne pas utiliser |

Les exemples donnés dans le prompt ne doivent jamais venir de `test`. S'ils viennent de `val`, les retirer du score de validation.

## `id_split.json`

Un seul objet JSON :

| Clé | Contenu |
|---|---|
| `source` | Origine des images |
| `seed` | Graine du tirage (42) |
| `par_type_et_sexe` | Nombre de documents tirés par type et par sexe, en val et en test |
| `splits` | Liste des identifiants de chaque ensemble : `val`, `test`, `reserve`, `exclus` |
| `raisons_exclusion` | Pour chaque document exclu, la liste des motifs |

## `id_gold.jsonl`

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

## Utilisation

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

## Régénérer

Relancer le notebook redonne les mêmes fichiers. Si le résultat diffère d'un fichier existant, il s'arrête sans l'écraser : supprimer ce fichier pour changer volontairement de split. Les scores obtenus avant et après ne sont alors plus comparables.
