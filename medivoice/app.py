"""Démo Gradio de MediVoice sur des audios et pièces d'identité fictifs."""

import argparse

from .pipeline import ErreurPipeline, formater, pipeline


def generer(audio, image):
    if not audio or image is None:
        return "", None, "Ajoutez un audio et une image de pièce d'identité fictive."

    import torch

    if not torch.cuda.is_available():
        return "", None, "Ce pipeline requiert un GPU CUDA. Activez un GPU T4 dans Colab."
    try:
        resultat = pipeline(audio, image)
    except ErreurPipeline as erreur:
        return "", None, str(erreur)
    return formater(resultat), resultat.model_dump(mode="json"), "Fiche générée. Vérifiez les champs."


def creer_interface():
    import gradio as gr

    with gr.Blocks(title="MediVoice") as demo:
        gr.Markdown(
            "# MediVoice\n"
            "Prototype pédagogique pour données fictives. Les champs et le niveau FRENCH "
            "peuvent être erronés. MediVoice ne remplace pas un professionnel de santé."
        )
        with gr.Row():
            audio = gr.Audio(label="Audio du patient", sources=["upload"], type="filepath")
            image = gr.Image(label="Pièce d'identité fictive", sources=["upload"], type="pil")
        bouton = gr.Button("Générer la fiche", variant="primary")
        statut = gr.Textbox(label="État", interactive=False)
        with gr.Row():
            fiche = gr.Textbox(label="Fiche", lines=13, interactive=False)
            json_final = gr.JSON(label="JSON final")
        bouton.click(generer, inputs=[audio, image], outputs=[fiche, json_final, statut], concurrency_limit=1)
    return demo.queue(default_concurrency_limit=1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--partager", action="store_true", help="Crée un lien public pour la démo fictive.")
    args = cli.parse_args()
    creer_interface().launch(share=args.partager)
