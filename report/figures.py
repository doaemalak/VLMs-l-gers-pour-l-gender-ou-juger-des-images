"""Génère les figures du rapport dans report/figures/.

Usage (depuis la racine du dépôt) :
    python report/figures.py

Produit :
  fig_quantification.png  — où porte la quantification (schéma + octets par poids)
  fig_protocole.png       — les deux protocoles : 2 VLM × 3 précisions, puis option A
  fig_lora.png            — scores CLIP des 4 conditions (barres + p-values)
  grille_2lignes.png      — les 2 premières lignes de la grille de génération
  fig_demo.png            — 4 captures extraites de demo/video_demo.mp4
"""
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

BLEU = "#0b3d6b"
BLEU_CLAIR = "#dbe7f2"
GRIS = "#6e7781"
GRIS_CLAIR = "#eef1f4"
ORANGE = "#c9770a"
VERT = "#1a7f37"

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": "#9aa4ae"})


# --------------------------------------------------------------------------- outils
def _box(ax, x, y, w, h, text, fc=BLEU_CLAIR, ec=BLEU, fs=8.2, bold=False, color="#111"):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                       fc=fc, ec=ec, lw=1.1, zorder=2)
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=3,
            fontweight="bold" if bold else "normal", color=color, linespacing=1.25)


def _arrow(ax, p1, p2, color=GRIS, lw=1.2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=11,
                                 lw=lw, color=color, zorder=1, linestyle=ls,
                                 shrinkA=0, shrinkB=0))


def _canvas(w_in, h_in):
    fig, ax = plt.subplots(figsize=(w_in, h_in))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


# --------------------------------------------------------------------------- 1. quantification
def fig_quantification():
    fig, ax = _canvas(10.5, 3.4)
    ax.text(0, 88, "Où porte la quantification", fontsize=9.5, fontweight="bold", color=BLEU)

    y, h = 47, 22
    _box(ax, 0, y, 14, h, "Image\n(photo)", fc=GRIS_CLAIR, ec=GRIS)
    _box(ax, 19, y, 29, h, "Encodeur d'images\nfloat16\nNON quantifié", fc="#fff4e0", ec=ORANGE, fs=7.6)
    _box(ax, 53, y, 28, h, "Modèle de langage\nquantifié\n16 → 8 → 4 bits", fc=BLEU_CLAIR, ec=BLEU, fs=7.6)
    _box(ax, 86, y, 14, h, "Légende\n(texte)", fc=GRIS_CLAIR, ec=GRIS)
    for x1, x2 in [(14, 19), (48, 53), (81, 86)]:
        _arrow(ax, (x1 + 0.6, y + h / 2), (x2 - 0.6, y + h / 2))

    ax.text(50, 33, "seul le décodeur de texte est quantifié (l'encodeur d'images reste en float16)",
            ha="center", fontsize=7.4, color=GRIS, style="italic")

    ax.text(0, 24, "Octets par poids", fontsize=8.5, fontweight="bold", color=BLEU)
    precisions = [("16 bits — 2 octets", 2.0, BLEU, 0),
                  ("8 bits — 1 octet", 1.0, BLEU_CLAIR, 32),
                  ("4 bits — 0,5 octet", 0.5, "#7fa8cc", 64)]
    for lab, val, col, x in precisions:
        ax.add_patch(FancyBboxPatch((x, 5), val * 13, 8.5, boxstyle="round,pad=0.3,rounding_size=0.8",
                                    fc=col, ec=BLEU, lw=1))
        ax.text(x + val * 13 / 2, 16, lab, ha="center", va="bottom", fontsize=7.4)
    ax.text(0, 0.2, "→ 2 fois moins de mémoire en 8 bits, 4 fois moins en 4 bits",
            fontsize=7.4, color=GRIS, style="italic")

    fig.savefig(os.path.join(OUT, "fig_quantification.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- 2. protocole
def fig_protocole():
    fig, ax = _canvas(10.5, 6.4)

    # ---------------- A : comparaison des VLM
    ax.text(0, 97, "A · Comparer deux VLM sur le même jeu d'images",
            fontsize=9.5, fontweight="bold", color=BLEU)
    _box(ax, 0, 60, 17, 22, "500 images\nFlickr8k\n5 légendes\n(graine 42)", fc=GRIS_CLAIR, ec=GRIS, fs=7.4)
    _box(ax, 22, 86, 36, 9, "VLM 1 · Qwen2.5-VL-3B (3,8 Md)", fc=BLEU_CLAIR, ec=BLEU, fs=7.8, bold=True)
    _box(ax, 22, 64, 36, 9, "VLM 2 · SmolVLM (2,2 Md)", fc=BLEU_CLAIR, ec=BLEU, fs=7.8, bold=True)
    for yy in [75.5, 53.5]:
        for i, lab in enumerate(["16 bits", "8 bits", "4 bits"]):
            _box(ax, 22 + i * 12, yy, 11, 8, lab, fc="white", ec=BLEU, fs=7)
    _box(ax, 68, 53, 32, 42, "6 configurations\n\nCIDEr\nmémoire GPU max\ntemps par image",
         fc="#e9f4ea", ec=VERT, fs=8)
    _arrow(ax, (17.6, 74), (21.4, 84))
    _arrow(ax, (17.6, 67), (21.4, 66))
    _arrow(ax, (57.6, 79), (67.4, 79), color=BLEU)
    _arrow(ax, (57.6, 57), (67.4, 57), color=BLEU)

    # ---------------- B : option A
    ax.text(0, 47.5, "B · Option A : des légendes de VLM pour entraîner une LoRA",
            fontsize=9.5, fontweight="bold", color=BLEU)
    _box(ax, 0, 24, 15, 16, "116 photos\nde chiens\n(≥ 3 légendes / 5)", fc=GRIS_CLAIR, ec=GRIS, fs=7.2)
    _box(ax, 19, 34, 15, 7.5, "93 entraînement", fc=BLEU_CLAIR, ec=BLEU, fs=7.2)
    _box(ax, 19, 24, 15, 7.5, "23 test", fc="#fff4e0", ec=ORANGE, fs=7.2)
    _arrow(ax, (15.5, 35), (18.5, 37.5))
    _arrow(ax, (15.5, 29), (18.5, 27.5))

    for i, lab in enumerate(["légendes humaines", "légendes VLM 2 normal", "légendes VLM 2 4 bits"]):
        _box(ax, 37, 37.5 - i * 6.6, 18, 5.2, lab, fc="white", ec=BLEU, fs=6.9)
        _arrow(ax, (34.5, 38), (36.5, 40.1 - i * 6.6), lw=0.9)

    _box(ax, 60, 29, 14, 12, "3 LoRA\nSD 1.5\nrang 8 · 400 pas", fc=BLEU_CLAIR, ec=BLEU, fs=7.2)
    _arrow(ax, (55.5, 36), (59.5, 35))

    _box(ax, 78, 32, 22, 11, "184 images générées\n23 phrases × 2 graines\n× 4 conditions", fc="#e9f4ea", ec=VERT, fs=7.2)
    _arrow(ax, (74.5, 36), (77.5, 37))
    _arrow(ax, (34.5, 25), (77.5, 33), color=ORANGE, ls="--", lw=1.0)
    ax.text(56, 19.5, "23 phrases jamais vues", fontsize=6.6, color=ORANGE, ha="center", style="italic")

    _box(ax, 78, 13, 22, 11, "CLIP texte · CLIP photo\nWilcoxon apparié", fc="#f4ecf9", ec="#7a4fbf", fs=7.4)
    _arrow(ax, (89, 31.5), (89, 24.5))

    fig.savefig(os.path.join(OUT, "fig_protocole.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- 3. LoRA (barres)
def fig_lora():
    conds = ["Sans LoRA", "LoRA\nhumain", "LoRA VLM 2\nnormal", "LoRA VLM 2\n4 bits"]
    photo = [76.97, 79.38, 79.06, 78.62]
    texte = [28.62, 28.53, 28.37, 28.52]
    d_photo = ["", "+2,42\np = 0,0006", "+2,10\np = 0,017", "+1,65\np = 0,045"]
    d_texte = ["", "−0,09", "−0,25", "−0,10"]
    cols = [GRIS, VERT, "#3f8f57", "#86c39a"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))

    for ax, vals, deltas, ymin, ymax, title, ylab in [
        (axes[0], photo, d_photo, 75.5, 80.6, "Ressemblance aux vraies photos (CLIP photo)", "score CLIP (×100)"),
        (axes[1], texte, d_texte, 27.8, 29.2, "Respect du texte (CLIP texte)", "score CLIP (×100)"),
    ]:
        bars = ax.bar(range(4), vals, color=cols, width=0.62)
        ax.set_xticks(range(4)); ax.set_xticklabels(conds, fontsize=7.6)
        ax.set_ylim(ymin, ymax); ax.set_title(title, fontsize=9, color=BLEU, pad=8)
        ax.set_ylabel(ylab, fontsize=7.6)
        ax.tick_params(axis="y", labelsize=7.2)
        ax.grid(axis="y", color="#e3e7eb", lw=0.6); ax.set_axisbelow(True)
        for i, (b, v, d) in enumerate(zip(bars, vals, deltas)):
            ax.text(b.get_x() + b.get_width() / 2, v + (ymax - ymin) * 0.015, f"{v:.2f}".replace(".", ","),
                    ha="center", fontsize=7.2, color="#333")
            if d:
                ax.text(b.get_x() + b.get_width() / 2, v + (ymax - ymin) * 0.12, d,
                        ha="center", fontsize=6.8, color=VERT, linespacing=1.15)

    axes[0].text(0.5, -0.36, "axe tronqué ; seules les 3 comparaisons à la référence sont annotées",
                 transform=axes[0].transAxes, ha="center", fontsize=6.6, color=GRIS, style="italic")
    axes[1].text(0.5, -0.36, "écarts < 1 % : la LoRA n'a pas dégradé la consigne",
                 transform=axes[1].transAxes, ha="center", fontsize=6.6, color=GRIS, style="italic")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_lora.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- 4. grille (2 lignes)
def grille_2lignes():
    src = os.path.join(ROOT, "results", "lora", "grille_generation.png")
    im = Image.open(src)
    w, h = im.size
    im.crop((0, 0, w, int(h * 0.505))).save(os.path.join(OUT, "grille_2lignes.png"))
    print(f"grille : {w}×{h} -> 2 lignes sur 4")


# --------------------------------------------------------------------------- 5. captures de la démo
def fig_demo():
    video = os.path.join(ROOT, "demo", "video_demo.mp4")
    moments = [
        (4.5, "(a) VLM 2 (SmolVLM) · 4 bits\nlégende produite"),
        (9.0, "(b) VLM 1 (Qwen2.5-VL-3B) · 4 bits\nautre légende"),
        (13.5, "(c) mode Score\nle modèle répond 7"),
        (23.0, "(d) onglet génération · « Sans LoRA »\nimage générée"),
    ]
    tmp = os.path.join(OUT, "_frame.png")
    crops = []
    for t, label in moments:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(t), "-i", video,
                        "-frames:v", "1", tmp], check=True)
        im = Image.open(tmp).convert("RGB")
        W, H = im.size
        crops.append((im.crop((int(W * 0.093), int(H * 0.085), int(W * 0.90), int(H * 0.955))), label))
    if os.path.exists(tmp):
        os.remove(tmp)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.6))
    for ax, (im, label) in zip(axes.ravel(), crops):
        ax.imshow(im)
        ax.axis("off")
        ax.set_title(label, fontsize=7.6, color=BLEU, pad=4, linespacing=1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_demo.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_quantification()
    fig_protocole()
    fig_lora()
    grille_2lignes()
    fig_demo()
    print("figures écrites dans", OUT)
