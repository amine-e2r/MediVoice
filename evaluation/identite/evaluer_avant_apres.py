"""Compare deux extractions d'identité sur le même split MIDV-2020.

Depuis la racine du projet, avec les dépendances installées et un GPU CUDA :
    python -m evaluation.identite.evaluer_avant_apres

Par défaut, le prompt actuel est comparé à l'extraction par libellé, avec le
même modèle et la même résolution. Utiliser --split test après le choix sur val.
"""

import argparse
import gc
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Annotated

from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from medivoice import identite
from medivoice.donnees import DOSSIER_IDENTITE, RACINE, verifier_fichiers


PROMPT_PAR_LIBELLE = """Transcris les champs visibles d'une pièce d'identité.
Associe chaque valeur à son libellé imprimé. Recopie la casse, les accents et
l'ordre des composantes. Ne corrige, ne traduis et ne translittère aucun nom.

Renvoie un seul objet JSON avec les clés obligatoires "premier_nom",
"second_nom", "prenoms" et "date_naissance". Mets null pour tout champ
absent ou illisible. Sur une image sans document, renvoie quatre valeurs null.

- "premier_nom" : valeur de Surname ou du premier champ de nom de famille.
- "second_nom" : valeur du second champ de nom de famille, s'il est imprimé
  dans un champ distinct. Sinon, mets null et garde le nom complet dans
  "premier_nom". Une suite de mots dans un même champ reste entière.
- "prenoms" : tout le champ Given name(s), dans l'ordre imprimé.
- En Espagne, lis PRIMER APELLIDO, SEGUNDO APELLIDO et NOMBRE séparément.
- En Russie, lis Фамилия pour "premier_nom" et uniquement Имя pour "prenoms".
  Garde le cyrillique. Ignore Отчество et mets "second_nom" à null.
- Sur les pièces grecques et azerbaïdjanaises, recopie la version latine
  imprimée sous le libellé du champ correspondant. Ignore le patronyme.
- Convertis la date de naissance en AAAA-MM-JJ. Pour un passeport grec, si
  l'année comporte deux chiffres, lis 19xx au-delà de 26 et 20xx sinon.
  Ignore les dates de délivrance et d'expiration.

Utilise les champs imprimés hors MRZ. Réponds sans commentaire ni balise Markdown."""

CHAMPS = ("nom", "prenom", "date_naissance")
INDICATEURS = {
    "json_valide": "JSON valide",
    "nom_exact": "Nom exact",
    "prenom_exact": "Prénom exact",
    "date_naissance_exact": "Naissance exacte",
    "identite_exacte": "Identité complète",
}
VERSIONS = ("Avant", "Après")
STRATEGIES = {"standard": identite.PROMPT, "par-libelle": PROMPT_PAR_LIBELLE}
BLOC_JSON = re.compile(
    r"(?P<balise>\x60{3,})[ \t]*(?:json)?[ \t]*\r?\n"
    r"(?P<contenu>.*?)(?:\r?\n[ \t]*(?P=balise))?",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class Reglage:
    modele: str
    strategie: str
    max_pixels: int
    max_new_tokens: int = identite.MAX_TOKENS
    precision: str = "float16"
    do_sample: bool = False


TexteNonVide = Annotated[str, Field(min_length=1)]


class ChampsParLibelle(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    premier_nom: TexteNonVide | None
    second_nom: TexteNonVide | None
    prenoms: TexteNonVide | None
    date_naissance: date | None


def decoder_identite(texte, strategie):
    if strategie == "standard":
        return identite.valider_reponse_identite(texte)

    texte = texte.strip()
    bloc = BLOC_JSON.fullmatch(texte)
    if bloc is not None:
        texte = bloc["contenu"].strip()
    champs = ChampsParLibelle.model_validate_json(texte)
    noms = [nom for nom in (champs.premier_nom, champs.second_nom) if nom is not None]
    return {
        "nom": " ".join(noms) or None,
        "prenom": champs.prenoms,
        "date_naissance": champs.date_naissance.isoformat() if champs.date_naissance else None,
    }


def charger_documents(split, dossier_identite):
    splits = json.loads((RACINE / "splits/id_split.json").read_text(encoding="utf-8"))["splits"]
    manifeste = (RACINE / "splits/id_gold.jsonl").read_text(encoding="utf-8").splitlines()
    lignes = [json.loads(ligne) for ligne in manifeste if ligne.strip()]
    lignes_split = [d for d in lignes if d["split"] == split]
    documents = {d["doc_id"]: d for d in lignes_split}
    ids = splits[split]
    if (not ids or len(ids) != len(set(ids)) or len(documents) != len(lignes_split)
            or set(ids) != documents.keys()):
        raise ValueError(f"Les manifestes d'identité divergent pour le split {split}.")
    documents = [documents[doc_id] for doc_id in ids]
    verifier_fichiers(dossier_identite / d["image"] for d in documents)
    return documents


def generer(chemin, reglage, modele, processeur, consigne):
    import torch

    with Image.open(chemin) as image:
        photo = ImageOps.exif_transpose(image).convert("RGB")
    entrees = processeur(text=[consigne], images=[photo], return_tensors="pt").to(modele.device)
    with torch.inference_mode():
        jetons = modele.generate(
            **entrees, max_new_tokens=reglage.max_new_tokens, do_sample=reglage.do_sample,
        )
    nouveaux = jetons[:, entrees.input_ids.shape[1]:]
    return processeur.batch_decode(nouveaux, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)[0]


def _nfc(valeur):
    return unicodedata.normalize("NFC", valeur) if isinstance(valeur, str) else valeur


def observer(document, texte, reglage, version, secondes):
    erreur = None
    try:
        predit = decoder_identite(texte, reglage.strategie)
    except (ValidationError, identite.ReponseIdentiteInvalide) as exc:
        predit = None
        erreur = str(exc)
    attendu = document["gold"]
    exact = {f"{champ}_exact": predit is not None and _nfc(predit[champ]) == _nfc(attendu[champ])
             for champ in CHAMPS}
    return {
        "version": version,
        "doc_id": document["doc_id"],
        "type": document["type"],
        "attendu": attendu,
        "predit": predit,
        "sortie_brute": texte,
        "erreur_json": erreur,
        "json_valide": predit is not None,
        **exact,
        "identite_exacte": all(exact.values()),
        "secondes": secondes,
    }


def mesurer_version(reglage, version, documents, dossier_identite, journal):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processeur = AutoProcessor.from_pretrained(reglage.modele, max_pixels=reglage.max_pixels)
    processeur_image = processeur.image_processor
    taille = getattr(processeur_image, "size", {})
    if "longest_edge" not in taille:
        raise ValueError("Le processeur doit prendre en charge un budget visuel de type Qwen-VL.")
    processeur_image.size = {**taille, "longest_edge": reglage.max_pixels}
    modele = AutoModelForImageTextToText.from_pretrained(
        reglage.modele, torch_dtype=getattr(torch, reglage.precision),
        device_map={"": 0}, attn_implementation="sdpa",
    ).eval()
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": STRATEGIES[reglage.strategie]},
    ]}]
    consigne = processeur.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    observations = []
    for i, document in enumerate(documents, 1):
        debut = perf_counter()
        texte = generer(dossier_identite / document["image"], reglage, modele, processeur, consigne)
        observation = observer(document, texte, reglage, version, perf_counter() - debut)
        observations.append(observation)
        journal.write(json.dumps(observation, ensure_ascii=False) + "\n")
        journal.flush()
        if i % 20 == 0 or i == len(documents):
            print(f"{version} · {i}/{len(documents)}", flush=True)

    execution = {
        "pic_vram_gio": torch.cuda.max_memory_allocated() / 1024**3,
        "revision": getattr(modele.config, "_commit_hash", None),
        "processeur_image": type(processeur_image).__name__,
        "taille_processeur_image": dict(processeur_image.size),
    }
    return observations, execution


def exporter_bilan(observations, sortie, split):
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    lignes = pd.DataFrame(observations)
    mesures = list(INDICATEURS)
    globales = lignes.groupby("version")[mesures].mean().T.reindex(columns=VERSIONS).mul(100)
    globales = globales.rename(index=INDICATEURS)
    globales["Écart (points)"] = globales["Après"] - globales["Avant"]
    globales.to_csv(sortie / "scores_avant_apres.csv", encoding="utf-8-sig", index_label="Mesure")

    groupes = lignes.groupby(["type", "version"])
    par_type = groupes[mesures].mean().mul(100).assign(effectif=groupes.size())
    par_type.to_csv(sortie / "scores_par_type.csv", encoding="utf-8-sig")

    couleurs = ["#66788A", "#007F79"]
    ax = globales[list(VERSIONS)].plot.bar(figsize=(10, 5), rot=12, color=couleurs)
    ax.set(title=f"Évaluation identité · avant et après · {split} (n={lignes.doc_id.nunique()})",
           ylabel="Pourcentage", ylim=(0, 108), xlabel="")
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter())
    for barres in ax.containers:
        ax.bar_label(barres, fmt="%.1f%%", padding=2, fontsize=8)
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax.figure.tight_layout()
    ax.figure.savefig(sortie / "comparaison_identite.png", dpi=160)
    plt.close(ax.figure)

    par_type_exact = par_type["identite_exacte"].unstack("version").reindex(columns=VERSIONS)
    ax = par_type_exact.plot.barh(figsize=(9, 6), color=couleurs)
    ax.set(title=f"Identité entièrement exacte par type de pièce · {split}",
           xlabel="Pourcentage", ylabel="", xlim=(0, 100))
    ax.xaxis.set_major_formatter(PercentFormatter())
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    ax.figure.tight_layout()
    ax.figure.savefig(sortie / "comparaison_identite_par_type.png", dpi=160)
    plt.close(ax.figure)

    paires = lignes.pivot(index="doc_id", columns="version", values="identite_exacte")
    return {
        "effectif": len(paires),
        "scores_pct": globales.to_dict(),
        "documents_corriges": int((~paires["Avant"] & paires["Après"]).sum()),
        "regressions": int((paires["Avant"] & ~paires["Après"]).sum()),
        "latence_mediane_s": lignes.groupby("version")["secondes"].median().to_dict(),
    }


def _parametres(reglage):
    return {**asdict(reglage), "prompt": STRATEGIES[reglage.strategie]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", choices=("val", "test"), default="val")
    cli.add_argument("--identites", type=Path, default=DOSSIER_IDENTITE)
    cli.add_argument("--sortie", type=Path)
    cli.add_argument("--modele-apres", default=identite.MODELE)
    cli.add_argument("--strategie-apres", choices=STRATEGIES, default="par-libelle")
    cli.add_argument("--max-pixels-apres", type=int, default=identite.MAX_PIXELS)
    cli.add_argument("--verifier-donnees", action="store_true")
    args = cli.parse_args()
    if args.max_pixels_apres <= 0:
        cli.error("--max-pixels-apres doit être positif.")

    documents = charger_documents(args.split, args.identites)
    if args.verifier_donnees:
        print(f"{len(documents)} images du split {args.split} vérifiées.")
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Cette évaluation requiert un GPU CUDA.")

    import transformers

    avant = Reglage(identite.MODELE, "standard", identite.MAX_PIXELS)
    apres = Reglage(args.modele_apres, args.strategie_apres, args.max_pixels_apres)
    configurations = dict(zip(VERSIONS, map(_parametres, (avant, apres))))
    differences = [cle for cle in configurations["Avant"]
                   if configurations["Avant"][cle] != configurations["Après"][cle]]
    horodatage = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    sortie = args.sortie or RACINE / "output/evaluation/identite" / horodatage
    sortie.mkdir(parents=True, exist_ok=False)
    parametres = {
        "split": args.split, "documents": [d["doc_id"] for d in documents],
        "configurations": configurations, "parametres_differents": differences,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    (sortie / "parametres.json").write_text(json.dumps(parametres, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(f"Évaluation identité · {args.split} · {len(documents)} pièces · {sortie}", flush=True)
    observations, executions = [], {}
    with (sortie / "predictions.jsonl").open("x", encoding="utf-8") as journal:
        for version, reglage in zip(VERSIONS, (avant, apres)):
            try:
                details, executions[version] = mesurer_version(
                    reglage, version, documents, args.identites, journal,
                )
                observations.extend(details)
            finally:
                gc.collect()
                torch.cuda.empty_cache()

    bilan = {**exporter_bilan(observations, sortie, args.split), "executions": executions}
    (sortie / "bilan.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Résultats de l'évaluation identité dans {sortie}")


if __name__ == "__main__":
    main()
