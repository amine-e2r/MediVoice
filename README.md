# Medivoice : tâches à faire

Audio du patient (dans sa langue) + photo de sa pièce d'identité → **fiche de triage en français**.

Rendu : **4 décembre 2026**. Contexte : [rapport.tex](rapport.tex).

![Schéma du pipeline](img/pipeline.png)

## 1. Dataset voix

- [x] Choisir les langues et écrire les scénarios patients (texte source, français, fiche attendue)
- [x] **Voix synthétiques** : générer les audios avec un TTS
- [ ] **Voix naturelles** : enregistrer des volontaires (avec consentement)
- [ ] Séparer train / val / test

## 2. Dataset carte

- [x] Demander l'accès à MIDV-2020
- [ ] Sélectionner les images et préparer les annotations en JSON
- [ ] Séparer val / test

## 3. Pipeline

- [ ] Fixer les formats JSON échangés entre les modules
- [ ] **ASR** (Whisper) : audio → texte + langue
- [ ] **Traduction** (NLLB) : texte → français
- [ ] **Identité** (Qwen2.5-VL) : photo → JSON
- [ ] **Fiche** (LLM) : texte français + identité → fiche JSON
- [ ] Assembler le tout et faire la démo Gradio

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
