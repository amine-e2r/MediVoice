"""Traduction déterministe vers le français avec NLLB-200 distillé."""

import re
from functools import lru_cache

MODELE = "facebook/nllb-200-distilled-600M"
CODES_LANGUE = {"en": "eng_Latn", "es": "spa_Latn", "it": "ita_Latn"}
CIBLE = "fra_Latn"
MAX_SOURCE = 512


@lru_cache(maxsize=1)
def _charger_modele():
    import torch
    from transformers import AutoModelForSeq2SeqLM

    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if appareil == "cuda" else torch.float32
    modele = AutoModelForSeq2SeqLM.from_pretrained(MODELE, torch_dtype=dtype)
    return modele.to(appareil).eval()


@lru_cache(maxsize=len(CODES_LANGUE))
def _charger_tokenizer(langue: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODELE, src_lang=CODES_LANGUE[langue])


def _segments(texte: str, tokenizer):
    """Découpe aux fins de phrase puis raccourcit les segments longs sans troncature."""
    def limiter(segment):
        if len(tokenizer.encode(segment, verbose=False)) <= MAX_SOURCE:
            yield segment
            return
        mots = segment.split()
        if len(mots) < 2:
            raise ValueError("Un segment dépasse la longueur acceptée par NLLB.")
        milieu = len(mots) // 2
        yield from limiter(" ".join(mots[:milieu]))
        yield from limiter(" ".join(mots[milieu:]))

    for phrase in re.split(r"(?<=[.!?…])\s+(?!\d)|[\r\n]+", texte):
        if phrase.strip():
            yield from limiter(phrase.strip())


def traduire(texte: str, langue: str) -> str:
    """Traduit en français les transcriptions anglaises, espagnoles ou italiennes."""
    texte = texte.strip()
    if not texte:
        raise ValueError("Le texte à traduire est vide.")
    if langue == "fr":
        return texte
    if langue not in CODES_LANGUE:
        raise ValueError(f"Langue non prise en charge : {langue}.")

    import torch

    tokenizer = _charger_tokenizer(langue)
    modele = _charger_modele()
    cible = tokenizer.convert_tokens_to_ids(CIBLE)
    if cible is None or cible == tokenizer.unk_token_id:
        raise RuntimeError("Le jeton de langue française est absent du tokenizer NLLB.")
    traductions = []
    with torch.inference_mode():
        for segment in _segments(texte, tokenizer):
            entree = tokenizer(segment, return_tensors="pt").to(modele.device)
            jetons = modele.generate(
                **entree, forced_bos_token_id=cible, max_new_tokens=512,
                do_sample=False, num_beams=1,
            )
            if jetons[0, -1].item() != tokenizer.eos_token_id or jetons.shape[1] >= 513:
                raise ValueError("NLLB a atteint sa limite de génération.")
            traduction = tokenizer.batch_decode(jetons, skip_special_tokens=True)[0].strip()
            if not traduction:
                raise ValueError("NLLB a produit un segment vide.")
            traductions.append(traduction)
    return " ".join(traductions)


def liberer_modele() -> None:
    _charger_modele.cache_clear()
    _charger_tokenizer.cache_clear()
