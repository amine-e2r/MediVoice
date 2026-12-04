"""Essai temporaire du prompt d'identité anglais sur une paire fictive.

Depuis la racine du projet, avec les dépendances installées et un GPU CUDA :
    python -m evaluation.identite.essai_prompt_anglais

Dans le notebook Colab de démo, exécuter la cellule de préparation, puis
lancer la même commande en la précédant de !. Utiliser --audio-id et
--doc-id pour choisir une autre paire du manifeste.
"""

import argparse
import json
import re
from datetime import date, datetime, timezone
from unittest.mock import patch

from medivoice import identite
from medivoice.donnees import DOSSIER_AUDIO, DOSSIER_IDENTITE, RACINE, charger_manifestes, verifier_fichiers
from medivoice.identite import valider_reponse_identite as valider_reponse_originale
from medivoice.pipeline import pipeline


# Prompt anglais par type utilisé lors de la comparaison sur 60 pièces.
PROMPT_ANGLAIS = """DOCUMENT

The image may show the front of a national identity card or the personal-data
page of a passport, including an internal passport. It may contain a portrait,
multilingual labels, names in more than one printed form, a patronymic,
document numbers, and separate dates of birth, issue, and expiry.
It may also contain a machine-readable zone (MRZ).

EXTRACTION

Use the human-readable fields and their printed labels. Ignore the MRZ.

- "nom" is the complete family name. If two family-name fields are printed,
  read them in their labeled order and join them with one space.
- "prenom" contains all the printed given names, in order. Exclude a separately
  labeled patronymic. If the same name is printed in two forms, copy one form
  only. Prefer the printed international form when it is clearly identified.
- "date_naissance" is the date from the date-of-birth field. Convert it to
  YYYY-MM-DD. For a two-digit birth year, read 00–26 as 2000–2026 and 27–99
  as 1927–1999. Ignore issue and expiry dates and dates embedded in IDs.

Copy names character by character. Preserve the printed script, case, accents,
hyphens, apostrophes, and component order. Join lines belonging to the same
field with one space. Do not translate, transliterate, or correct names.

DOCUMENT-SPECIFIC RULES

Identify the document by its title, issuing country, and field layout.
Apply only the matching rule. If no layout matches, use the general rules.

- Albanian ID card. Read Mbiemri/Surname, Emri/Given name, and
  Datëlindja/Date of birth. Read the birth date as DD-MM-YYYY.
- Azerbaijani passport. Under Soyadı/Surname and Given name, patronymic,
  use the lower printed name line when two forms appear. The upper given-name
  line may include a patronymic. Read Date of birth as DD.MM.YYYY.
- Spanish DNI. Join PRIMER APELLIDO and SEGUNDO APELLIDO in that exact order.
  Keep the first surname alone if the second field is blank. Read all given
  names under NOMBRE. Read FECHA DE NACIMIENTO as DD MM YYYY.
- Estonian ID card. Use Perekonnanimi/Surname, Eesnimed/Given names, and
  Sünniaeg/Date of birth. Read the printed DD.MM.YYYY date above Personal code.
- Finnish ID card. Use Sukunimi/Efternamn (1), Etunimet/Förnamn (2), and
  Syntymäaika/Födelsedatum (6). Use the main birth-date field with the full year.
- Greek passport. Use the printed Latin line under 1 Surname for "nom" and
  under 2 Name for "prenom". Read field 5 Date of birth as DD Mon YY.
  If the month is printed as Okt, use October.
- Latvian passport. Use field 1 Uzvārds/Surname and field 2 Vārds(-i)/Given
  name(s). Preserve the printed Latvian diacritics. Read field 6 Date of birth
  as DD.MM.YYYY, ignoring the trailing period.
- Russian internal passport. Read the Cyrillic value on the Фамилия line for
  "nom" and only the value on the Имя line for "prenom". Stop before the
  separate Отчество line. Read Дата рождения as DD.MM.YYYY.
- Serbian passport. Use the printed values under Презиме/Surname and
  Име/Given name, including any diacritics. Read Датум рођења/Date of birth
  as DD.MM.YYYY.
- Slovak ID card. Use Priezvisko/Surname, Meno/Given names, and
  Dátum narodenia/Date of birth. Read the date as DD.MM.YYYY.

OUTPUT

Return one JSON object with exactly these keys:
{"nom": null, "prenom": null, "date_naissance": null}

Replace each null with the extracted string when the field is readable.
Use null only for fields that are missing or unreadable. If no identity document
is recognizable, leave all three fields null. Output JSON only, without Markdown.
"""

_MOIS_ABREGES = dict(
    zip("jan feb mar apr may jun jul aug sep oct nov dec".split(), range(1, 13))
) | {"okt": 10}


def _date_iso(valeur: object) -> str | None:
    if not isinstance(valeur, str):
        return None

    texte = valeur.strip()
    numerique = re.fullmatch(r"([0-9]{2})([.\- ])\s*([0-9]{2})\2\s*([0-9]{4})\.?", texte)
    if numerique:
        jour, _, mois, annee = numerique.groups()
    else:
        litterale = re.fullmatch(r"([0-9]{2})\s+([A-Za-z]{3})\s+([0-9]{2})", texte)
        if litterale is None or litterale[2].lower() not in _MOIS_ABREGES:
            return None
        jour, mois_imprime, annee_courte = litterale.groups()
        mois = _MOIS_ABREGES[mois_imprime.lower()]
        annee = int(annee_courte)
        annee += 1900 if annee > 26 else 2000

    try:
        return date(int(annee), int(mois), int(jour)).isoformat()
    except ValueError:
        return None


def valider_avec_dates_iso(texte: str) -> dict[str, str | None]:
    """Applique le contrat d'identité après conversion des dates complètes reconnues."""
    try:
        return valider_reponse_originale(texte)
    except identite.ReponseIdentiteInvalide as erreur:
        bloc = re.fullmatch(r"\s*\x60{3}(?:json)?\s*(.*?)\s*\x60{3}\s*", texte, re.I | re.S)
        try:
            objet = json.loads(bloc[1] if bloc else texte)
        except json.JSONDecodeError:
            raise erreur from None
        convertie = _date_iso(objet.get("date_naissance")) if isinstance(objet, dict) else None
        if convertie is None:
            raise
        objet["date_naissance"] = convertie
        return valider_reponse_originale(json.dumps(objet, ensure_ascii=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--audio-id", default="p14_fr", help="Identifiant audio du manifeste.")
    cli.add_argument("--doc-id", default="aze_passport/01", help="Identifiant de pièce du manifeste.")
    args = cli.parse_args()

    voix, _, documents = charger_manifestes()
    try:
        audio = DOSSIER_AUDIO / voix[args.audio_id]["path"]
        image = DOSSIER_IDENTITE / documents[args.doc_id]["image"]
    except KeyError as erreur:
        cli.error(f"Identifiant introuvable : {erreur}")
    verifier_fichiers((audio, image))

    import torch

    if not torch.cuda.is_available():
        cli.error("Activez un GPU CUDA dans Colab avant de lancer cet essai.")

    from transformers.utils import is_bitsandbytes_available

    if not is_bitsandbytes_available(check_library_only=True):
        cli.error("Installez les dépendances de requirements.txt avant de relancer Python.")

    from medivoice.export_pdf import generer_pdf

    with (
        patch.object(identite, "PROMPT", PROMPT_ANGLAIS),
        patch.object(identite, "valider_reponse_identite", valider_avec_dates_iso),
    ):
        fiche = pipeline(audio, image)

    horodatage = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    doc_id = args.doc_id.replace("/", "-")
    nom_pdf = f"fiche_triage_anglais_{args.audio_id}_{doc_id}_{horodatage}.pdf"
    pdf = RACINE / "output/pdf" / nom_pdf
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(generer_pdf(fiche, exemple=True))

    print(fiche.model_dump_json(indent=2))
    print(f"PDF généré : {pdf}")


if __name__ == "__main__":
    main()
