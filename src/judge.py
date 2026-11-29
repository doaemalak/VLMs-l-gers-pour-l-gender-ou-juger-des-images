"""Option B : le VLM juge des images (score), à comparer avec des humains.

STATUT : option NON RETENUE dans ce projet (nous avons fait l'option A, cf.
notebook 06). Ce module n'est appelé par aucun notebook ; il est conservé pour
un prolongement éventuel et pour le mode « Score » de la démo, qui pose la même
question au modèle (via `models.ask`) sans collecter de notes humaines.

Pour aller au bout de l'option B, il faudrait :
  1. générer des images (ou en choisir),
  2. les faire noter par plusieurs humains (fichier `results/human_scores.csv`),
  3. appeler `metrics.correlation(vlm_scores, human_scores)` (Spearman, Kendall),
  4. discuter l'accord obtenu.
"""
import re

import pandas as pd
from tqdm import tqdm

from .models import ask
from .utils import load_image


def parse_score(text: str) -> float | None:
    """Extrait le premier nombre de la réponse du VLM (None si absent)."""
    m = re.search(r"\d+(?:[.,]\d+)?", text)
    return float(m.group().replace(",", ".")) if m else None


def judge_images(model, processor, paths: list[str], cfg: dict) -> pd.DataFrame:
    rows = []
    for p in tqdm(paths, desc="Jugements"):
        img = load_image(p, cfg.get("image_size"))
        answer = ask(model, processor, img, cfg["judge_prompt"], max_new_tokens=10)
        rows.append({"path": p, "answer": answer, "score": parse_score(answer)})
    return pd.DataFrame(rows)
