"""Détection de langue et transcription avec la configuration du notebook Whisper."""

from functools import lru_cache
from pathlib import Path

MODELE = "openai/whisper-large-v3-turbo"
FREQUENCE = 16000
LANGUES = ("fr", "en", "es", "it")


@lru_cache(maxsize=1)
def _charger():
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if appareil == "cuda" else torch.float32
    processeur = WhisperProcessor.from_pretrained(MODELE)
    modele = WhisperForConditionalGeneration.from_pretrained(MODELE, torch_dtype=dtype)
    return processeur, modele.to(appareil).eval()


def lire_audio(chemin: str | Path):
    import numpy as np
    import soundfile as sf

    audio, frequence = sf.read(chemin, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("L'audio est vide, silencieux ou invalide.")
    if frequence != FREQUENCE:
        import librosa

        audio = librosa.resample(audio, orig_sr=frequence, target_sr=FREQUENCE)
    return audio


def _detecter_langue(processeur, modele, audio):
    import torch

    features = processeur(
        audio[:30 * FREQUENCE], sampling_rate=FREQUENCE, return_tensors="pt"
    ).input_features
    debut = torch.tensor([[modele.generation_config.decoder_start_token_id]], device=modele.device)
    logits = modele(
        input_features=features.to(modele.device, modele.dtype), decoder_input_ids=debut
    ).logits[0, -1].float()
    jetons = modele.generation_config.lang_to_id
    index = logits[list(jetons.values())].argmax().item()
    return list(jetons)[index].strip("<|>")


def transcrire(audio: str | Path) -> dict[str, str]:
    """Renvoie le texte transcrit et le code langue détecté sans filtrer les langues."""
    import torch

    signal = lire_audio(audio)
    processeur, modele = _charger()
    long = len(signal) > 30 * FREQUENCE
    options = {"truncation": False, "padding": "longest"} if long else {}
    with torch.inference_mode():
        langue = _detecter_langue(processeur, modele, signal)
        entrees = processeur(
            signal, sampling_rate=FREQUENCE, return_tensors="pt", return_attention_mask=True,
            **options,
        )
        jetons = modele.generate(
            input_features=entrees.input_features.to(modele.device, modele.dtype),
            attention_mask=entrees.attention_mask.to(modele.device),
            language=langue, task="transcribe", return_timestamps=long,
            do_sample=False, num_beams=1,
        )
    texte = processeur.batch_decode(jetons, skip_special_tokens=True)[0].strip()
    if not texte:
        raise ValueError("Whisper n'a produit aucun texte.")
    return {"texte": texte, "langue": langue}


def liberer_modele() -> None:
    _charger.cache_clear()
