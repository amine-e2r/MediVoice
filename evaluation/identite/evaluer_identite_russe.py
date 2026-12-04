"""Évalue l'identité sur les passeports intérieurs russes de MIDV-2020.

Depuis la racine du projet, sur Colab avec un GPU CUDA :
    python -m evaluation.identite.evaluer_identite_russe
"""

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from medivoice import identite
from medivoice.donnees import DOSSIER_IDENTITE, RACINE, verifier_fichiers

from .evaluer_avant_apres import INDICATEURS, Reglage, generer, observer


REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
MAX_PIXELS_ELEVES = 2048 * 28 * 28
PRECISION_PRENOM = """

Sur le passeport intérieur russe, repère les lignes à droite de la photo.
Pour "nom", recopie la valeur en face du libellé Фамилия.
Pour "prenom", recopie uniquement la valeur en face du libellé Имя.
Garde toutes ses composantes, mais arrête-toi à la fin de cette ligne.
La valeur en face de Отчество, sur la ligne distincte suivante, est le patronyme.
Elle ne fait pas partie du prénom. Recopie les lettres cyrilliques telles qu'elles
sont imprimées, y compris les majuscules."""

CONFIGURATIONS = {
    "Référence": (identite.PROMPT, identite.MAX_PIXELS),
    "Prompt russe": (identite.PROMPT + PRECISION_PRENOM, identite.MAX_PIXELS),
    "Résolution élevée": (identite.PROMPT, MAX_PIXELS_ELEVES),
    "Prompt et résolution": (identite.PROMPT + PRECISION_PRENOM, MAX_PIXELS_ELEVES),
}


def charger_passeports(dossier_identite):
    manifeste = RACINE / "splits/id_gold.jsonl"
    with manifeste.open(encoding="utf-8") as fichier:
        lignes = (json.loads(ligne) for ligne in fichier if ligne.strip())
        documents = [
            d for d in lignes if d["type"] == "rus_internalpassport" and d["split"] == "val"
        ]
    if not documents:
        raise ValueError(f"Aucun passeport intérieur russe sur val dans {manifeste}.")
    verifier_fichiers(dossier_identite / d["image"] for d in documents)
    return documents


def exporter_scores(observations, sortie):
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    mesures = {**INDICATEURS, "boucle_exclamations": "Boucle de !"}
    lignes = pd.DataFrame(observations)
    groupes = lignes.groupby("version", sort=False)
    scores = groupes[list(mesures)].sum().astype(int).rename(columns=mesures)
    scores.insert(0, "Documents", groupes.size())
    scores.to_csv(sortie / "scores_russes.csv", encoding="utf-8-sig", index_label="Configuration")

    ax = scores[list(mesures.values())].T.plot.bar(figsize=(11, 5), rot=17)
    ax.set(title="Évaluation identité · passeports intérieurs russes · val",
           ylabel="Nombre de documents", ylim=(0, scores["Documents"].max() + 1))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    ax.figure.tight_layout()
    ax.figure.savefig(sortie / "comparaison_identite_russe.png", dpi=160)
    plt.close(ax.figure)
    print(scores.to_string())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--identites", type=Path, default=DOSSIER_IDENTITE)
    cli.add_argument("--sortie", type=Path)
    cli.add_argument("--verifier-donnees", action="store_true")
    args = cli.parse_args()

    documents = charger_passeports(args.identites)
    if args.verifier_donnees:
        print(f"{len(documents)} passeports intérieurs russes vérifiés sur val.")
        return

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Cette évaluation requiert un GPU CUDA. Activez le GPU de Colab.")

    import transformers

    modele = transformers.AutoModelForImageTextToText.from_pretrained(
        identite.MODELE, revision=REVISION, torch_dtype=torch.float16,
        device_map={"": 0}, attn_implementation="sdpa",
    ).eval()
    processeurs = {}
    for pixels in (identite.MAX_PIXELS, MAX_PIXELS_ELEVES):
        processeur = transformers.AutoProcessor.from_pretrained(
            identite.MODELE, revision=REVISION, max_pixels=pixels,
        )
        processeur_image = processeur.image_processor
        processeur_image.size = {**processeur_image.size, "longest_edge": pixels}
        processeurs[pixels] = processeur

    horodatage = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    sortie = args.sortie or RACINE / "output/evaluation/identite/russe" / horodatage
    sortie.mkdir(parents=True, exist_ok=False)
    reglages = {
        version: Reglage(identite.MODELE, "standard", pixels)
        for version, (_, pixels) in CONFIGURATIONS.items()
    }
    parametres = {
        "split": "val",
        "documents": [d["doc_id"] for d in documents],
        "revision": REVISION,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "configurations": {
            version: {**asdict(reglages[version]), "prompt": prompt}
            for version, (prompt, _) in CONFIGURATIONS.items()
        },
    }
    (sortie / "parametres.json").write_text(
        json.dumps(parametres, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    observations = []
    with (sortie / "predictions.jsonl").open("x", encoding="utf-8") as journal:
        for version, (prompt, pixels) in CONFIGURATIONS.items():
            print(f"{version} · {len(documents)} pièces", flush=True)
            processeur = processeurs[pixels]
            messages = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": prompt},
            ]}]
            consigne = processeur.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            for document in documents:
                debut = perf_counter()
                texte = generer(
                    args.identites / document["image"], reglages[version], modele, processeur, consigne,
                )
                ligne = observer(document, texte, reglages[version], version, perf_counter() - debut)
                brut = texte.strip()
                ligne["boucle_exclamations"] = len(brut) > 1 and not brut.strip("!")
                observations.append(ligne)
                journal.write(json.dumps(ligne, ensure_ascii=False) + "\n")
                journal.flush()

    exporter_scores(observations, sortie)
    print(f"Résultats de l'évaluation russe dans {sortie}")


if __name__ == "__main__":
    main()
