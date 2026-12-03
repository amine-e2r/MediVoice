"""Export d'une fiche de triage validée au format PDF A4."""

from datetime import date
from functools import lru_cache
from io import BytesIO
from os import environ
from pathlib import Path
from threading import Lock
from xml.sax.saxutils import escape

from pydantic import BaseModel
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


_LANGUES = {"fr": "Français", "en": "Anglais", "es": "Espagnol", "it": "Italien"}
_TEXTE = colors.HexColor("#16313B")
_SECONDAIRE = colors.HexColor("#48616A")
_ACCENT = colors.HexColor("#006C67")
_FOND = colors.HexColor("#F0F6F5")
_BORD = colors.HexColor("#D3E2E0")
_VERROU_PDF = Lock()


@lru_cache(maxsize=1)
def _enregistrer_polices() -> None:
    windows = Path(environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidats = (
        (windows, "segoeui.ttf", "segoeuib.ttf"),
        (Path("/usr/share/fonts/truetype/dejavu"), "DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
        (Path("/usr/share/fonts/truetype/liberation2"), "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"),
        (Path("/System/Library/Fonts/Supplemental"), "Arial.ttf", "Arial Bold.ttf"),
    )
    for dossier, nom_normal, nom_gras in candidats:
        normal, gras = dossier / nom_normal, dossier / nom_gras
        if normal.is_file() and gras.is_file():
            pdfmetrics.registerFont(TTFont("MediVoice", str(normal)))
            pdfmetrics.registerFont(TTFont("MediVoiceGras", str(gras)))
            return
    raise RuntimeError("Police PDF introuvable. Sur Linux, installez fonts-dejavu-core.")


def _panneau(cellules, largeurs, *, encadre=True):
    marge = 13 if encadre else 0
    regles = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), marge),
        ("RIGHTPADDING", (0, 0), (-1, -1), marge),
        ("TOPPADDING", (0, 0), (-1, -1), marge),
        ("BOTTOMPADDING", (0, 0), (-1, -1), marge),
    ]
    if encadre:
        regles.extend([
            ("BACKGROUND", (0, 0), (-1, -1), _FOND),
            ("BOX", (0, 0), (-1, -1), 0.65, _BORD),
        ])
    return Table([cellules], colWidths=largeurs, style=TableStyle(regles), hAlign="LEFT", splitInRow=1)


def _valeur(valeur, suffixe="") -> str:
    return "Non renseigné" if valeur is None else f"{valeur}{suffixe}"


def _liste(valeurs: list[str] | None) -> str:
    if valeurs is None:
        return "Non renseigné"
    return ", ".join(valeurs) if valeurs else "Aucun"


def generer_pdf(fiche: BaseModel, *, exemple: bool = False) -> bytes:
    """Convertit une FicheFinale validée en bytes PDF, utilisables dans Streamlit."""
    donnees = fiche.model_dump(mode="json")
    identite = donnees["identite"]
    naissance = identite["date_naissance"]
    if naissance is not None:
        naissance = date.fromisoformat(naissance).strftime("%d/%m/%Y")

    def style(nom, taille, ligne, couleur=_TEXTE, *, gras=False, **options):
        return ParagraphStyle(
            nom, fontName="MediVoiceGras" if gras else "MediVoice",
            fontSize=taille, leading=ligne, textColor=couleur, **options,
        )

    styles = {
        "marque": style("Marque", 12, 16, _ACCENT, gras=True),
        "exemple": style("Exemple", 10, 15, _SECONDAIRE, alignment=TA_RIGHT),
        "titre": style("Titre", 35, 44, gras=True),
        "section": style("Section", 15, 21, gras=True, keepWithNext=True),
        "libelle": style("Libellé", 10, 14, _SECONDAIRE, gras=True, keepWithNext=True),
        "texte": style("Texte", 12, 17),
        "fort": style("Texte fort", 12, 18, gras=True),
        "niveau": style("Niveau", 23, 28, _ACCENT, gras=True),
    }

    def p(texte, genre="texte"):
        return Paragraph(escape(texte), styles[genre])

    def champ(libelle, valeur):
        return [p(libelle, "libelle"), Spacer(1, 3), p(valeur)]

    def section(titre):
        return [Spacer(1, 18), p(titre, "section"), Spacer(1, 7)]

    with BytesIO() as sortie, _VERROU_PDF:
        # ReportLab partage les polices TrueType enregistrées entre les documents.
        _enregistrer_polices()
        doc = SimpleDocTemplate(
            sortie, pagesize=A4, leftMargin=48, rightMargin=48, topMargin=46,
            bottomMargin=44, title="MediVoice | Fiche de triage", author="MediVoice",
        )
        largeur = doc.width - 12  # marges internes du cadre ReportLab
        symptomes = [p("•  " + symptome) for symptome in donnees["symptomes"]]
        contenu = [
            _panneau([p("MediVoice", "marque"), p("Exemple fictif" if exemple else "", "exemple")],
                     [largeur / 2] * 2, encadre=False),
            Spacer(1, 7), p("Fiche de triage", "titre"), Spacer(1, 18),
            _panneau([
                champ("Nom", _valeur(identite["nom"])) + [Spacer(1, 8)]
                + champ("Prénom", _valeur(identite["prenom"])),
                champ("Date de naissance", _valeur(naissance)),
                champ("Âge", _valeur(identite["age"], " ans")),
                champ("Langue de l’audio", _LANGUES[donnees["langue"]]),
            ], [largeur * .29, largeur * .25, largeur * .16, largeur * .30]),
            Spacer(1, 12),
            _panneau([
                p(donnees["niveau_french"], "niveau"),
                [p("Niveau FRENCH suggéré", "fort"), p("À valider par le soignant", "libelle")],
            ], [62, largeur - 62]),
            *section("Motif et symptômes"),
            p(donnees["motif"], "fort"), Spacer(1, 6),
            *(symptomes or [p("Aucun symptôme déclaré")]),
            Spacer(1, 9), *champ("Douleur", _valeur(donnees["douleur"], " / 10")),
            *section("Allergies et traitements"),
            _panneau([
                champ("Allergies", _liste(donnees["allergies"])),
                champ("Traitements", _liste(donnees["traitements"])),
            ], [largeur / 2] * 2),
            *section("Résumé"), p(donnees["resume"]),
        ]
        doc.build(contenu)
        return sortie.getvalue()
