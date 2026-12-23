"""Génère rapport_projet7.pdf à partir de rapport_projet7.md et style.css.

Le sommaire est construit à partir des titres, avec leurs numéros de page :
le PDF est produit deux fois, la première sert à trouver ces numéros.

Usage :
    pip install pypandoc_binary playwright pypdfium2     # Google Chrome doit être installé
    python report/generer_pdf.py
"""
import html
import re
from pathlib import Path

import pypandoc
import pypdfium2
from playwright.sync_api import sync_playwright

ICI = Path(__file__).resolve().parent
PDF = ICI / "rapport_projet7.pdf"


def sommaire(titres, pages) -> str:
    return "".join(f'<a class="n{n}" href="#{i}"><span>{t}</span><i></i><span>{pages.get(i, "")}</span></a>'
                   for n, i, t in titres)


def pages_des_titres(titres) -> dict:
    """Cherche chaque titre, dans l'ordre, à partir de la page qui suit la garde."""
    doc = pypdfium2.PdfDocument(PDF)
    lignes = [[" ".join(x.split()) for x in p.get_textpage().get_text_range().splitlines()] for p in doc]
    doc.close()
    pages, p = {}, 1
    for _, ident, titre in titres:
        cible = " ".join(html.unescape(titre).split())
        # une ligne du sommaire se termine par un numéro : seule l'égalité exacte compte
        p = next(k for k in range(p, len(lignes)) if cible in lignes[k] and (k > 1 or cible == "Résumé"))
        pages[ident] = p + 1
    return pages


def main() -> None:
    corps = pypandoc.convert_file(str(ICI / "rapport_projet7.md"), "html5", extra_args=["--wrap=none"])
    titres = [(int(n), i, re.sub("<[^>]+>", "", t))
              for n, i, t in re.findall(r'<h([12])[^>]*?id="([^"]+)"[^>]*>(.*?)</h\1>', corps, re.S)]
    titres = [x for x in titres if x[2] != "Sommaire"]
    page = ICI / "_rapport.html"
    pages = {}
    with sync_playwright() as pw:
        nav = pw.chromium.launch(channel="chrome")
        onglet = nav.new_page()
        for _ in range(2):
            complet = corps.replace('<div class="sommaire">', '<div class="sommaire">' + sommaire(titres, pages), 1)
            page.write_text('<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">'
                            "<title>Petits modèles vision-langage, rapport du projet 7</title>"
                            f'<link rel="stylesheet" href="style.css"></head><body>{complet}</body></html>',
                            encoding="utf-8")
            onglet.goto(page.as_uri())
            onglet.pdf(path=str(PDF), prefer_css_page_size=True, print_background=True, tagged=True, outline=True)
            pages = pages_des_titres(titres)
        nav.close()
    page.unlink()
    for _, i, t in titres:
        print(pages[i], html.unescape(t))


if __name__ == "__main__":
    main()
