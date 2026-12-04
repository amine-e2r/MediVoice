import json
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


class FicheMedicale(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    motif: str
    symptomes: list[str]
    douleur: int | None = Field(ge=0, le=10)
    allergies: list[str] | None
    traitements: list[str] | None
    niveau_french: Literal["1", "2", "3A", "3B", "4", "5"]
    resume: str


model = None
tokenizer = None


def charger_modele():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    global model, tokenizer

    if model is not None:
        return model, tokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Un GPU CUDA est nécessaire.")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.float16
    )

    model.eval()

    return model, tokenizer
SYSTEM_PROMPT = (
    Path(__file__).parent / "prompt_final.txt"
).read_text(encoding="utf-8")

def construire_messages(transcription_fr, age):

    age_text = str(age) if age is not None else "Non renseigné"

    user_prompt = f"""
    Âge du patient : {age_text}

    Discours du patient :
    {transcription_fr}

    Génère la fiche médicale au format JSON.
    """

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]
def generer_fiche(transcription_fr, age):
    import torch

    model, tokenizer = charger_modele()

    messages = construire_messages(transcription_fr, age)

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    debut = response.find("{")
    fin = response.rfind("}")

    if debut == -1 or fin == -1:
        raise ValueError(f"Aucun JSON trouvé : {response}")

    data = json.loads(response[debut:fin + 1])

    fiche = FicheMedicale.model_validate(data)

    return fiche.model_dump()
def liberer_modele():
    import torch

    global model, tokenizer

    model = None
    tokenizer = None

    import gc
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
