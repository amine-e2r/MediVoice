"""Assemblage audio + pièce d'identité vers une fiche Pydantic."""

import gc
from dataclasses import dataclass, field
from datetime import date
from threading import Lock
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import asr, fiche, identite, traduction

DATE_REF = date(2026, 12, 4)
Langue = Literal["fr", "en", "es", "it"]
_VERROU = Lock()


class Identite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nom: str | None
    prenom: str | None
    date_naissance: date | None
    age: int | None = Field(ge=0, le=130)


class EnTete(BaseModel):
    model_config = ConfigDict(extra="forbid")

    identite: Identite
    langue: Langue


class FicheFinale(fiche.FicheMedicale, EnTete):
    """Fiche complète consommée par le JSON, Gradio et l'export PDF."""


class ErreurPipeline(RuntimeError):
    def __init__(self, etape: str, message: str):
        super().__init__(message)
        self.etape = etape


@dataclass
class TracePipeline:
    transcription: str | None = None
    langue: str | None = None
    transcription_fr: str | None = None
    identite: Identite | None = None
    mesures: dict[str, dict] = field(default_factory=dict)
    temps_total_s: float = 0.0


def calculer_age(naissance: date | None, reference: date = DATE_REF) -> int | None:
    if naissance is None:
        return None
    anniversaire_passe = (reference.month, reference.day) >= (naissance.month, naissance.day)
    age = reference.year - naissance.year - (not anniversaire_passe)
    if not 0 <= age <= 130:
        raise ValueError("La date de naissance donne un âge hors de l'intervalle 0–130 ans.")
    return age


def lire_identite_avec_age(image, reference: date = DATE_REF) -> Identite:
    champs = identite.lire_identite(image)
    naissance = champs["date_naissance"]
    naissance = date.fromisoformat(naissance) if naissance is not None else None
    return Identite(**{**champs, "date_naissance": naissance}, age=calculer_age(naissance, reference))


def _etape(nom, action, liberer, trace):
    import torch

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    debut = perf_counter()
    try:
        resultat = action()
        if cuda:
            torch.cuda.synchronize()
        return resultat
    except Exception as erreur:
        raise ErreurPipeline(nom, f"L'étape {nom} a échoué.") from erreur
    finally:
        trace.mesures[nom] = {
            "secondes": perf_counter() - debut,
            "pic_vram_gio": torch.cuda.max_memory_allocated() / 1024**3 if cuda else None,
        }
        liberer()
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()


def executer_pipeline(audio, image, *, trace: TracePipeline, reference: date = DATE_REF) -> FicheFinale:
    """Exécute le pipeline et renseigne la trace fournie par l'appelant."""
    with _VERROU:
        debut = perf_counter()
        try:
            asr_resultat = _etape("Whisper", lambda: asr.transcrire(audio), asr.liberer_modele, trace)
            trace.transcription = asr_resultat["texte"]
            langue = trace.langue = asr_resultat["langue"]
            if langue not in asr.LANGUES:
                raise ErreurPipeline("Whisper", f"Langue détectée non prise en charge : {langue}.")
            trace.transcription_fr = trace.transcription if langue == "fr" else _etape(
                "NLLB", lambda: traduction.traduire(trace.transcription, langue), traduction.liberer_modele, trace
            )
            trace.identite = _etape(
                "Qwen-VL", lambda: lire_identite_avec_age(image, reference), identite.liberer_modele, trace
            )
            medicale = _etape(
                "Qwen médical", lambda: fiche.generer_fiche(trace.transcription_fr, trace.identite.age),
                fiche.liberer_modele, trace,
            )
            try:
                return FicheFinale(identite=trace.identite, langue=langue, **medicale)
            except ValidationError as erreur:
                raise ErreurPipeline("Assemblage", "La fiche finale ne respecte pas le schéma.") from erreur
        finally:
            trace.temps_total_s = perf_counter() - debut


def pipeline(audio, image) -> FicheFinale:
    """Prend un chemin audio et une image PIL ou un chemin image."""
    return executer_pipeline(audio, image, trace=TracePipeline())


def formater(resultat: FicheFinale) -> str:
    def valeur(v):
        return "Non renseigné" if v is None else str(v)

    def liste(elements):
        return "Non renseigné" if elements is None else ", ".join(elements) or "Aucun(e)"

    personne = resultat.identite
    langue = {"fr": "Français", "en": "Anglais", "es": "Espagnol", "it": "Italien"}
    douleur = f"{resultat.douleur}/10" if resultat.douleur is not None else "Non renseigné"
    age = f"{personne.age} ans" if personne.age is not None else "Non renseigné"
    return "\n".join([
        f"Nom : {valeur(personne.nom)}", f"Prénom : {valeur(personne.prenom)}",
        f"Date de naissance : {valeur(personne.date_naissance)}", f"Âge : {age}",
        f"Langue : {langue[resultat.langue]}", f"Motif : {resultat.motif}",
        f"Symptômes : {liste(resultat.symptomes)}", f"Douleur : {douleur}",
        f"Allergies : {liste(resultat.allergies)}", f"Traitements : {liste(resultat.traitements)}",
        f"FRENCH expérimental (à valider) : {resultat.niveau_french}", f"Résumé : {resultat.resume}",
    ])
