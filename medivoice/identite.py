"""Lecture des trois champs d'identité avec Qwen2.5-VL."""

import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, ValidationError

MODELE = "Qwen/Qwen2.5-VL-3B-Instruct"
MAX_PIXELS = 1280 * 28 * 28
MAX_TOKENS = 128
PROMPT = """Transcris les champs imprimés dans la zone lisible de la pièce d'identité.
Repère les libellés du nom de famille et du prénom avant de lire leurs valeurs.
Utilise les champs imprimés dans cette zone, sans reprendre la ligne codée MRZ.

Recopie chaque valeur caractère par caractère. Respecte les majuscules, minuscules,
accents, traits d'union et apostrophes imprimés. N'ajoute aucun accent par habitude
orthographique et ne corrige pas un nom. Garde toutes les composantes d'un champ,
dans leur ordre. Si elles sont sur plusieurs lignes, relie-les par un espace.

- Carte espagnole : mets les deux noms de famille (`Apellidos`) dans "nom", dans
  l'ordre, et tous les prénoms du champ `Nombre` dans "prenom".
- Document russe : recopie `Фамилия` dans "nom" et `Имя` dans "prenom", en
  cyrillique, avec la casse imprimée. Ignore la ligne `Отчество` (patronyme).
- Documents grecs et azerbaïdjanais : recopie la version latine imprimée de chaque
  champ, sans la retraduire et sans ajouter le patronyme au prénom.

Pour "date_naissance", lis la date de naissance et convertis-la en AAAA-MM-JJ.
Sur un passeport grec, pour une année sur deux chiffres, lis 19xx au-delà de 26
et 20xx sinon. Ignore les dates de délivrance et d'expiration.

Renvoie un seul objet JSON avec les trois clés obligatoires "nom", "prenom"
et "date_naissance". Mets null pour tout champ absent ou illisible. Si aucun
document n'est identifiable, renvoie trois valeurs null. Réponds sans commentaire
ni balise Markdown."""


class ReponseIdentiteInvalide(ValueError):
    """La sortie du modèle ne respecte pas le contrat JSON."""


class _ChampsIdentite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    nom: Annotated[str, Field(min_length=1)] | None
    prenom: Annotated[str, Field(min_length=1)] | None
    date_naissance: date | None


def valider_reponse_identite(texte: str) -> dict[str, str | None]:
    """Valide le JSON, éventuellement entouré d'un bloc de code Markdown."""
    texte = texte.strip()
    bloc = re.fullmatch(
        r"(?P<balise>`{3,})[ \t]*(?:json)?[ \t]*\r?\n"
        r"(?P<contenu>.*?)(?:\r?\n[ \t]*(?P=balise))?",
        texte,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if bloc is not None:
        texte = bloc["contenu"].strip()

    try:
        champs = _ChampsIdentite.model_validate_json(texte)
    except ValidationError as erreur:
        details = " | ".join(
            f"{'.'.join(map(str, probleme['loc'])) or 'réponse'} — {probleme['msg']}"
            for probleme in erreur.errors(include_url=False, include_context=False, include_input=False)
        )
        raise ReponseIdentiteInvalide(f"JSON d'identité invalide ({details}).") from erreur
    return champs.model_dump(mode="json")


@lru_cache(maxsize=1)
def _charger_modele():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Qwen2.5-VL nécessite un GPU CUDA pour cette configuration.")

    from transformers import Qwen2_5_VLForConditionalGeneration

    modele = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODELE,
        torch_dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    return modele.eval()


@lru_cache(maxsize=1)
def _charger_processeur(max_pixels: int):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(MODELE, max_pixels=max_pixels)


def generer_reponse_identite(
    image: str | Path | Image.Image, *, max_pixels: int = MAX_PIXELS
) -> str:
    """Renvoie le texte généré par Qwen avant toute validation JSON."""
    import torch

    if isinstance(image, Image.Image):
        photo = ImageOps.exif_transpose(image).convert("RGB")
    else:
        with Image.open(image) as fichier:
            photo = ImageOps.exif_transpose(fichier).convert("RGB")

    modele = _charger_modele()
    processeur = _charger_processeur(max_pixels)
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": PROMPT}],
        }
    ]
    consigne = processeur.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    entrees = processeur(text=[consigne], images=[photo], return_tensors="pt")
    entrees = entrees.to(modele.device)
    with torch.inference_mode():
        generation = modele.generate(**entrees, max_new_tokens=MAX_TOKENS, do_sample=False)

    nouveaux_tokens = generation[0, entrees.input_ids.shape[1]:]
    return processeur.decode(
        nouveaux_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


def lire_identite(
    image: str | Path | Image.Image, *, max_pixels: int = MAX_PIXELS
) -> dict[str, str | None]:
    """Lit une image avec Qwen et renvoie nom, prénom et date de naissance."""
    return valider_reponse_identite(generer_reponse_identite(image, max_pixels=max_pixels))


def liberer_modele() -> None:
    """Retire le modèle mis en cache avant de passer au LLM médical."""
    _charger_modele.cache_clear()
    _charger_processeur.cache_clear()
