# Résultats

Ce dossier contient les résultats **légers** du projet : figures, tableaux et
exemples générés. Les fichiers lourds (images, poids des LoRA) restent sur
Google Drive et ne sont pas dans Git.

## Ce qui est dans le dépôt

| Fichier | Contenu |
|---|---|
| `tableau_comparatif.csv` | Les 6 configurations (2 VLM × 3 précisions) : mémoire GPU max, temps par image, CIDEr |
| `memoire_score.png` | Figure du README : mémoire GPU et CIDEr selon la précision (notebook 04) |
| `lora/grille_generation.png` | Grille « même phrase, même graine, seule la LoRA change » (notebook 06, étape 9) |

`tableau_comparatif.csv` est la **transcription** des valeurs publiées dans le
`README.md` et `docs/MODEL_CARD.md`, avec les colonnes réellement lues par le
notebook 04. Les résumés machine complets (`results/captions/<modele>_<precision>.json`)
et les légendes image par image (`.csv`) sont produits sur Colab et enregistrés dans
`Mon Drive/projet7_results/` : ils ne sont pas versionnés, mais ils sont
**régénérables à l'identique** (graine 42, `do_sample=False`) :

```bash
python data/download.py --config configs/data.yaml
python -m src.run_captions --config configs/vlm2.yaml --precision 4bit
```

## Ce qui reste sur Google Drive (non versionné)

- `captions/<modele>_<precision>.csv` : une légende par image (500 lignes)
- `captions/<modele>_<precision>.json` : résumé chiffré (BLEU-4, ROUGE-L, CIDEr,
  mémoire, temps) — c'est ce que lit le notebook 03 pour construire le tableau
- `lora/<source>/pytorch_lora_weights.safetensors` : les 3 LoRA (quelques Mo)
- `lora/<source>/loss.csv` et `resume.json` : courbes d'apprentissage
- `lora/prompts_test.csv` : les 23 phrases de test
- `lora/courbes_loss.png` : figure des 3 courbes (notebook 06)
- `apercu_donnees.png` : aperçu des images et de leurs légendes (notebook 01)
- `lora/images/` : les 184 images générées

## Option B (non retenue)

Le sujet proposait aussi de comparer le jugement d'un VLM à celui d'humains.
Cette option n'a pas été évaluée : il n'y a donc **pas** de `human_scores.csv`.
Le code correspondant reste disponible dans `src/judge.py` et
`src/metrics.py::correlation` pour un prolongement éventuel.
