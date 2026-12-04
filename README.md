# MediVoice

Prototype pédagogique qui transforme un audio et une pièce d'identité fictive en fiche de pré-triage structurée en français. Le niveau FRENCH est expérimental et peut être erroné. Utiliser uniquement des données fictives. MediVoice ne remplace pas un professionnel de santé.

![Architecture de MediVoice](img/pipeline.png)

## Démo sur Colab

**Livrable à rendre : [MediVoice_Colab.ipynb](MediVoice_Colab.ipynb).** Ce notebook est autonome : il clone ce dépôt, contient le cas de démonstration (`p26_es` + `svk_id/11`, en base64) et a été exécuté sur un GPU T4 de Colab (sorties enregistrées). Chaque étape est commentée et comparée à sa référence. Le test intégré des 8 cas (section 6.1) se relance après avoir placé `MediVoice_test_audios.zip` et `MediVoice_test_images.zip` à la racine de Mon Drive.

L'ancienne démo, qui lit les données depuis Drive :

1. Placez le dossier `MediVoice` dans `Mon Drive`. Si vous avez l'archive `MediVoice-colab.zip`, extrayez-la pour obtenir ce dossier.
2. Ouvrez [pipeline_one_patient.ipynb](pipeline_one_patient.ipynb) dans Colab. Sélectionnez **Exécution → Modifier le type d'exécution → GPU T4**.
3. Lancez les cellules dans l'ordre. La première monte Drive et installe les dépendances. Vérifiez la variable `RACINE` si le projet est ailleurs. Le premier lancement télécharge les poids sur Colab.
4. Le cas espagnol `p26_es`, associé à la pièce fictive `svk_id/11`, affiche les sorties intermédiaires, le JSON et les temps. La cellule suivante génère le PDF dans `output/pdf/`.
5. Pour la démo interactive, passez `LANCER_GRADIO` à `True`. La cellule démarre l'interface et génère un lien public temporaire. Fermez-la après la démo. Sur une machine CUDA, `python -m medivoice.app` démarre une interface locale.

Les chemins par défaut sont `data/voix_synthetiques/*.wav` et `data/id/images/<type>/<numéro>.jpg`. Les fichiers binaires de données sont ignorés par Git. L'archive de démo fournit le cas de validation et les huit cas de test. Pour lancer les notebooks historiques sur leurs ensembles complets, utilisez les audios XTTS complets et les [templates MIDV-2020](https://l3i-share.univ-lr.fr/MIDV2020/midv2020.html). Les références versionnées sont décrites dans [splits/splits.md](splits/splits.md).

## Pipeline Python

```python
from medivoice.pipeline import pipeline

fiche = pipeline("data/voix_synthetiques/p26_es.wav", "data/id/images/svk_id/11.jpg")
print(fiche.model_dump_json(indent=2))
```

Whisper large-v3-turbo détecte la langue et transcrit. NLLB-200 distillé 600M traduit l'anglais, l'espagnol ou l'italien. Le français passe directement. Qwen2.5-VL-3B lit la pièce. Le programme calcule l'âge à la date de référence du 4 décembre 2026. Qwen2.5-7B-Instruct en NF4 utilise le texte français et l'âge pour produire les champs médicaux. Pydantic valide la fiche. Chaque modèle est libéré avant l'étape suivante. Gradio traite une fiche à la fois.

## Évaluation

Une fois la démo de validation vérifiée, passez `LANCER_TEST` à `True` dans le notebook. En ligne de commande, `python -m medivoice.evaluation --verifier-donnees` affiche les huit paires et contrôle leur présence. `python -m medivoice.evaluation` exécute ensuite le test sur CUDA. Les options `--audios` et `--identites` permettent de changer les dossiers de données. Le script sauvegarde les observations au fur et à mesure et produit un bilan dans `output/evaluation/`.

Les références sont celles des splits existants. L'échantillon comprend deux audios par langue, huit patients distincts et huit types de pièces. Le test compare la fiche du pipeline, la fiche avec le texte source de référence traduit par NLLB et la fiche avec le texte français de référence. Les mesures couvrent la langue, le WER simple, BLEU et chrF sur les traductions comparables, l'identité, les champs médicaux, le F1 exact des symptômes, le sous-triage et le sur-triage. Les taux s'interprètent avec leurs effectifs. Les temps de bout en bout incluent les chargements, et la première exécution peut inclure des téléchargements de poids. Le pic VRAM est celui de la mémoire allouée par PyTorch.

Les [résultats médicaux historiques](evaluation/fiche/) et les [sorties de Whisper sur validation](test_whisper.ipynb) sont conservés. [test_identite.ipynb](test_identite.ipynb) prévoit l'évaluation dédiée sur 60 documents de validation et 200 de test. Le [rapport PDF](rapport.pdf) expose les résultats disponibles et le protocole de test intégré.
