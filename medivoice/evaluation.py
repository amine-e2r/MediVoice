"""Évaluation de bout en bout sur huit patients distincts du test existant."""

import argparse
import json
import re
import unicodedata
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import mean

from . import asr, fiche, identite, traduction
from .donnees import DOSSIER_AUDIO, DOSSIER_IDENTITE, RACINE, charger_manifestes, verifier_fichiers
from .pipeline import ErreurPipeline, TracePipeline, calculer_age, executer_pipeline

AUDIOS_TEST = ("p11_fr", "p14_fr", "p21_en", "p25_en", "p32_es", "p33_es", "p41_it", "p45_it")
FRENCH = ("1", "2", "3A", "3B", "4", "5")
VARIANTES = ("pipeline", "source_reference", "francais_reference")
CHAMPS = ("motif", "douleur", "allergies", "traitements", "niveau_french")


def selectionner_cas(dossier_audio, dossier_identite):
    voix, scenarios, documents = charger_manifestes()
    disponibles = sorted(
        (d for d in documents.values() if d["split"] == "test"), key=lambda d: d["doc_id"]
    )
    cas, types_utilises, patients = [], set(), set()
    for audio_id in AUDIOS_TEST:
        audio = voix[audio_id]
        scenario = scenarios[audio["scenario_id"]]
        if (audio["split"] != "test" or scenario["split"] != "test"
                or scenario["commun"] or scenario["patient_id"] in patients):
            raise ValueError(f"Sélection de test invalide : {audio_id}")
        document = next(d for d in disponibles if d["sexe"] == scenario["sexe"]
                        and d["type"] not in types_utilises)
        types_utilises.add(document["type"])
        patients.add(scenario["patient_id"])
        cas.append((audio, scenario, document, dossier_audio / audio["path"],
                    dossier_identite / document["image"]))
    return cas


def _nfc(texte):
    return unicodedata.normalize("NFC", texte) if isinstance(texte, str) else texte


def _mots(texte):
    return " ".join(re.findall(r"\w+", _nfc(texte).casefold()))


def _symptomes(fiche_medicale):
    return {s.lower().strip() for s in fiche_medicale["symptomes"]} if fiche_medicale else set()


def _age_gold(document):
    naissance = document["gold"]["date_naissance"]
    return calculer_age(date.fromisoformat(naissance) if naissance is not None else None)


def _decrire_erreur(erreur):
    cause = erreur.__cause__ if isinstance(erreur, ErreurPipeline) and erreur.__cause__ else erreur
    return {"etape": getattr(erreur, "etape", None), "type": type(cause).__name__, "message": str(cause)}


def _pipeline(cas):
    audio, scenario, document, wav, image = cas
    trace = TracePipeline()
    resultat = None
    erreur = None
    try:
        resultat = executer_pipeline(wav, image, trace=trace)
        resultat = type(resultat).model_validate_json(resultat.model_dump_json()).model_dump(mode="json")
    except Exception as exc:
        resultat = None
        erreur = _decrire_erreur(exc)
    attendu_identite = {**document["gold"], "age": _age_gold(document)}
    return {
        "audio_id": audio["audio_id"], "doc_id": document["doc_id"],
        "langue_reference": audio["language"], "langue_detectee": trace.langue,
        "texte_source_reference": audio["text_ref"], "transcription_whisper": trace.transcription,
        "francais_reference": scenario["text_fr"], "francais_pipeline": trace.transcription_fr,
        "identite_reference": attendu_identite,
        "identite_predite": trace.identite.model_dump(mode="json") if trace.identite is not None else None,
        "medicale_reference": scenario["sheet_gold"], "pipeline": resultat, "erreur_pipeline": erreur,
        "temps_total_s": trace.temps_total_s, "mesures": trace.mesures,
    }


def _controles(lignes):
    """Change le texte seul, avec le même âge que dans le pipeline lorsque disponible."""
    import torch

    try:
        for ligne in lignes:
            ligne["erreurs_controles"] = {}
            try:
                ligne["francais_depuis_source_reference"] = traduction.traduire(
                    ligne["texte_source_reference"], ligne["langue_reference"]
                )
            except Exception as exc:
                ligne["francais_depuis_source_reference"] = None
                ligne["erreurs_controles"]["NLLB_source_reference"] = _decrire_erreur(exc)
    finally:
        traduction.liberer_modele()
        torch.cuda.empty_cache()

    try:
        for ligne in lignes:
            age = (ligne["identite_predite"] or {}).get("age")
            for variante, texte in (
                ("source_reference", ligne["francais_depuis_source_reference"]),
                ("francais_reference", ligne["francais_reference"]),
            ):
                ligne[variante] = None
                if texte is not None:
                    try:
                        ligne[variante] = fiche.generer_fiche(texte, age)
                    except Exception as exc:
                        ligne["erreurs_controles"][variante] = _decrire_erreur(exc)
    finally:
        fiche.liberer_modele()


def _scores_medicaux(lignes, variante):
    scores = dict.fromkeys(CHAMPS, 0)
    triage = dict.fromkeys(("exact", "sous_triage", "sur_triage", "indisponible"), 0)
    tp = fp = fn = valides = 0
    for ligne in lignes:
        prediction = ligne[variante]
        gold = ligne["medicale_reference"]
        predits, attendus = _symptomes(prediction), _symptomes(gold)
        tp += len(predits & attendus)
        fp += len(predits - attendus)
        fn += len(attendus - predits)
        if prediction is None:
            triage["indisponible"] += 1
            continue
        valides += 1
        for champ in CHAMPS:
            scores[champ] += prediction[champ] == gold[champ]
        ecart = FRENCH.index(prediction["niveau_french"]) - FRENCH.index(gold["niveau_french"])
        statut = "sous_triage" if ecart > 0 else "sur_triage" if ecart < 0 else "exact"
        triage[statut] += 1
    return {
        "json_valides": valides, "effectif": len(lignes), "exact_par_champ": scores,
        "symptomes_f1_micro": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "triage": triage,
    }


def _scores_voix(lignes):
    from jiwer import wer
    from sacrebleu.metrics import BLEU, CHRF

    transcrits = [l for l in lignes if l["transcription_whisper"] is not None]
    score_wer = wer(
        [_mots(l["texte_source_reference"]) for l in transcrits],
        [_mots(l["transcription_whisper"]) for l in transcrits],
    ) if transcrits else None
    etrangers = [l for l in lignes if l["langue_reference"] != "fr"]
    deux_sorties = [l for l in etrangers if l["langue_detectee"] == l["langue_reference"]
                    and l["francais_pipeline"] and l["francais_depuis_source_reference"]]
    traductions = {}
    references = [[l["francais_reference"] for l in deux_sorties]]
    for cle in ("francais_pipeline", "francais_depuis_source_reference"):
        hypotheses = [l[cle] for l in deux_sorties]
        traductions[cle] = {
            "chrf": CHRF().corpus_score(hypotheses, references).score if hypotheses else None,
            "bleu": BLEU().corpus_score(hypotheses, references).score if hypotheses else None,
        }
    return {
        "langues_exactes": sum(l["langue_detectee"] == l["langue_reference"] for l in lignes),
        "n_wer": len(transcrits), "wer_simple": score_wer,
        "n_traductions_appariees": len(deux_sorties), "n_audios_non_francais": len(etrangers),
        "traductions": traductions,
    }


def calculer_bilan(lignes):
    scores_id = dict.fromkeys(("nom", "prenom", "date_naissance", "age", "tout_exact"), 0)
    mesures = {}
    for ligne in lignes:
        predite = ligne["identite_predite"]
        if predite is not None:
            exact = {c: _nfc(predite[c]) == _nfc(v) for c, v in ligne["identite_reference"].items()}
            for champ, correct in exact.items():
                scores_id[champ] += correct
            scores_id["tout_exact"] += all(exact.values())
        for etape, mesure in ligne["mesures"].items():
            mesures.setdefault(etape, []).append(mesure)
    def pic_vram(valeurs):
        return max((m["pic_vram_gio"] for m in valeurs if m["pic_vram_gio"] is not None), default=None)

    return {
        "cas": len(lignes), "identite_exacte": scores_id, "voix": _scores_voix(lignes),
        "medical": {v: _scores_medicaux(lignes, v) for v in VARIANTES},
        "temps_total_moyen_s": mean(l["temps_total_s"] for l in lignes),
        "pic_vram_gio": pic_vram(m for valeurs in mesures.values() for m in valeurs),
        "modules": {
            etape: {"n": len(valeurs), "temps_moyen_s": mean(v["secondes"] for v in valeurs),
                    "pic_vram_gio": pic_vram(valeurs)} for etape, valeurs in mesures.items()
        },
    }


def evaluer(dossier_audio=DOSSIER_AUDIO, dossier_identite=DOSSIER_IDENTITE, sortie=None):
    import torch

    cas = selectionner_cas(Path(dossier_audio), Path(dossier_identite))
    verifier_fichiers(p for ligne in cas for p in ligne[-2:])
    if not torch.cuda.is_available():
        raise RuntimeError("L'évaluation requiert un GPU CUDA. Activez le GPU T4 dans Colab.")
    if sortie is None:
        horodatage = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        sortie = RACINE / "output/evaluation" / horodatage
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=False)
    lignes = []
    with (sortie / "pipeline.jsonl").open("x", encoding="utf-8") as fichier:
        for ligne in cas:
            detail = _pipeline(ligne)
            lignes.append(detail)
            fichier.write(json.dumps(detail, ensure_ascii=False) + "\n")
            fichier.flush()
            print(f"{detail['audio_id']} · {detail['doc_id']} · {detail['temps_total_s']:.1f} s", flush=True)
    _controles(lignes)
    bilan = calculer_bilan(lignes)
    with (sortie / "bilan.json").open("x", encoding="utf-8") as fichier:
        json.dump({
            "materiel": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "modeles": [asr.MODELE, traduction.MODELE, identite.MODELE, fiche.MODEL_ID],
            "bilan": bilan, "details": lignes,
        }, fichier, ensure_ascii=False, indent=2)
    print(f"Résultats enregistrés dans {sortie}")
    return bilan


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--audios", type=Path, default=DOSSIER_AUDIO)
    cli.add_argument("--identites", type=Path, default=DOSSIER_IDENTITE)
    cli.add_argument("--sortie", type=Path)
    cli.add_argument("--verifier-donnees", action="store_true", help="Vérifie les chemins sans charger de modèle.")
    args = cli.parse_args()
    if args.verifier_donnees:
        cas = selectionner_cas(args.audios, args.identites)
        for audio, _, doc, _, _ in cas:
            print(f"{audio['audio_id']} · {doc['doc_id']}")
        try:
            verifier_fichiers(p for ligne in cas for p in ligne[-2:])
        except FileNotFoundError as erreur:
            cli.exit(1, f"{erreur}\n")
    else:
        print(json.dumps(evaluer(args.audios, args.identites, args.sortie), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
