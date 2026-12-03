# Medivoice : tâches à faire

Audio du patient (dans sa langue) + photo de sa pièce d'identité → **fiche de triage en français**.

Rendu : **4 décembre 2026**. Contexte : [rapport.tex](rapport.tex).

![Schéma du pipeline](img/pipeline.png)

## 1. Dataset voix

- [x] Choisir les langues et écrire les scénarios patients (texte source, français, fiche attendue)
- [x] **Voix synthétiques** : générer les audios avec un TTS
  - [ ] Corriger le « punto » lu par XTTS en italien (`p38_it`, `p39_it`), recopier le manifeste dans `splits/` et relancer `test_whisper.ipynb`
  - [ ] Préciser dans le manifeste que la voix de `p12_fr` bégaie (audio gardé volontairement, cas difficile pour Whisper)
  - [ ] Écouter et valider les autres audios (en priorité les 10 audios italiens de test et le « non » de `p39_it`)
- [ ] **Voix naturelles** : enregistrer des volontaires (avec consentement)
- [x] Séparer val / test

## 2. Dataset carte

- [x] Demander l'accès à MIDV-2020
- [x] Sélectionner les images et préparer les annotations en JSON
- [x] Séparer val / test

## 3. Pipeline

- [x] Fixer les formats JSON échangés entre les modules ([pipeline_one_patient.ipynb](pipeline_one_patient.ipynb))
- [ ] **ASR** (Whisper) : audio → texte + langue
- [ ] **Traduction** (NLLB) : texte + langue → transcription en français
- [x] **Identité** (Qwen2.5-VL) : photo → nom, prénom, date de naissance (âge déduit par le programme) -> peut être améliorer pour les russes notamment
- [ ] **Fiche médicale** (LLM) : transcription en français + âge → motif, symptômes, douleur, allergies, traitements, niveau FRENCH, résumé
- [ ] **Fiche finale** (programme) : fiche médicale + identité + langue → fiche JSON
- [ ] Assembler le tout et faire la démo Gradio
- [x] **Export PDF** — fiche A4 générée depuis **FicheFinale**
## 4. Évaluation

- [ ] ASR : WER, voix synthétiques contre naturelles
- [ ] Traduction : BLEU, chrF
- [ ] Identité : exactitude par champ
- [ ] Fiche : JSON valides, F1 des champs, niveau d'urgence (sous-triage)
- [ ] Pipeline complet : qualité, temps, VRAM, analyse d'erreurs

## 5. Fine-tuning des modèles

- [ ] Choisir les modèles à améliorer d'après l'évaluation
- [ ] Fine-tuner (LoRA / QLoRA) sur train, régler sur val
- [ ] Comparer avant / après sur le même test
