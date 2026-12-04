"""Lecture des manifestes versionnés pour la démo et l'évaluation."""

import json
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_AUDIO = RACINE / "data/voix_synthetiques"
DOSSIER_IDENTITE = RACINE / "data/id"


def _index(chemin, cle):
    with chemin.open(encoding="utf-8") as fichier:
        lignes = (json.loads(ligne) for ligne in fichier if ligne.strip())
        return {ligne[cle]: ligne for ligne in lignes}


def charger_manifestes():
    return (
        _index(RACINE / "splits/voix_manifest.jsonl", "audio_id"),
        _index(RACINE / "scenarios/scenarios.jsonl", "scenario_id"),
        _index(RACINE / "splits/id_gold.jsonl", "doc_id"),
    )


def verifier_fichiers(chemins):
    manquants = [str(chemin) for chemin in chemins if not chemin.is_file()]
    if manquants:
        raise FileNotFoundError("Fichiers manquants :\n" + "\n".join(manquants))
