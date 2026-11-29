# Issues à créer — répartition du travail

Le sujet demande explicitement d'« utiliser des issues pour répartir les tâches » et
que « chaque membre contribue de manière visible ». Le dépôt n'en contenait aucune.
Ce fichier contient les **16 issues** du projet, prêtes à être créées : chacune
correspond à un lot de travail réellement effectué (ou restant), avec les fichiers
concernés et la commande de vérification.

Deux façons de les créer :

- **à la main** : GitHub → onglet *Issues* → *New issue* → copier le titre et le corps ;
- **en une commande** : exécuter le script en fin de fichier (nécessite `gh auth login`
  avec un compte ayant le droit d'écrire sur le dépôt).

Une fois créées, les fermer en référençant le commit correspondant
(ex. `git commit -m "Notebook 04 : précisions dans l'ordre normal, 8 bits, 4 bits (closes #9)"`).
C'est ce lien issue → commit qui rend la répartition visible pour le jury.

Étiquettes à créer au préalable (onglet *Labels*) : `données`, `modèles`,
`quantification`, `évaluation`, `lora`, `démo`, `documentation`, `rapport`.

---

## 1. Mettre en place la structure du dépôt

**Étiquettes :** `documentation`
**Corps :**

Créer l'arborescence demandée par le sujet : `README.md`, `notebooks/`, `src/`,
`configs/`, `data/`, `results/`, `demo/`, `report/`, `docs/`, plus un `.gitignore`
qui exclut les données et les modèles lourds.

- [x] Dossiers créés
- [x] `.gitignore` : `data/raw/`, `*.safetensors`, `*.pt`, `checkpoints/`
- [x] `requirements.txt`

## 2. Télécharger Flickr8k et tirer le sous-ensemble de 500 images

**Étiquettes :** `données`
**Corps :**

Script `data/download.py` + `configs/data.yaml` : téléchargement via `kagglehub`,
tirage de 500 images avec la graine 42, écriture de `data/subset/subset.csv`
(5 légendes de référence par image).

**Vérification :** `python data/download.py --config configs/data.yaml` puis
`len(pd.read_csv('data/subset/subset.csv')) == 500`.

## 3. Rédiger la fiche des données

**Étiquettes :** `données`, `documentation`
**Corps :**

`data/DATASHEET.md` : source, contenu, taille, sélection, préparation, licence,
et ce qui n'est pas versionné. Documenter aussi le sous-ensemble « chiens » de la LoRA
(116 images → 93 entraînement / 23 test).

## 4. Baseline : VLM 1 en précision normale

**Étiquettes :** `modèles`
**Corps :**

`notebooks/02_baseline.ipynb` : premier passage de Qwen2.5-VL-3B en float16 sur les 500
images, enregistrement des légendes et du résumé chiffré. Sert de point de comparaison
aux versions quantifiées.

## 5. Charger les VLM en 8 bits et 4 bits

**Étiquettes :** `modèles`, `quantification`
**Corps :**

`src/models.py` : `load_vlm(model_id, precision)` avec `BitsAndBytesConfig`
(8 bits, puis 4 bits NF4 + calcul float16).

Difficulté rencontrée : la multiplication 8 bits échoue sur l'encodeur d'images sur T4
(`cublasLt`). Solution : exclure l'encodeur d'images de la quantification via
`llm_int8_skip_modules` (motifs regex `.*\.visual`, `.*vision_model`, `lm_head`).

- [x] Les 3 précisions se chargent pour les 2 modèles
- [x] Choix documenté dans `docs/MODEL_CARD.md` (quantification partielle)

## 6. Lancer les 6 configurations sur les mêmes images

**Étiquettes :** `modèles`, `quantification`, `évaluation`
**Corps :**

`notebooks/03_modeles.ipynb` : boucle sur 2 modèles × 3 précisions, mêmes 500 images,
libération de la mémoire GPU entre chaque configuration, résultats dans Google Drive
(reprise après coupure si Colab s'arrête).

**Vérification :** 6 fichiers `results/captions/<modele>_<precision>.json`.

## 7. Mesurer la mémoire GPU et le temps par image

**Étiquettes :** `évaluation`, `quantification`
**Corps :**

`src/metrics.py` : `gpu_peak_gb()` (`torch.cuda.max_memory_allocated`),
`model_size_gb()` ; temps par image mesuré dans `src/caption.py`.
Objectif : vérifier le respect de la limite de 12 Go et chiffrer l'effet de la
quantification.

## 8. Calculer BLEU-4, ROUGE-L et CIDEr

**Étiquettes :** `évaluation`
**Corps :**

`src/metrics.py::caption_scores` avec `pycocoevalcap`, contre les 5 légendes de
référence de chaque image.

## 9. Notebook d'évaluation : figures et exemples visuels

**Étiquettes :** `évaluation`
**Corps :**

`notebooks/04_evaluation.ipynb` : tableau comparatif, figure mémoire/CIDEr avec la
ligne des 12 Go, et exemples visuels de légendes produites par les 6 configurations
sur les mêmes images.

## 10. Préparer les données de la LoRA (option A)

**Étiquettes :** `lora`, `données`
**Corps :**

`src/lora_data.py` + `configs/lora.yaml` : sélection des photos de chiens (au moins 3
légendes sur 5 contiennent *dog/puppy*), découpage 93/23 (graine 42), création de 3 jeux
`imagefolder` avec `metadata.jsonl` — mêmes images, seules les légendes changent.

## 11. Entraîner les 3 LoRA de Stable Diffusion 1.5

**Étiquettes :** `lora`
**Corps :**

`src/train_lora.py` : rang 8, lr 1e-4, 512 × 512, 400 mises à jour × 4 images, graine 42.
1,59 M paramètres entraînés (0,19 %), 13 minutes et 4,45 Go par LoRA sur T4.
Vérifier que les 3 LoRA diffèrent réellement (écarts de loss et de poids deux à deux).

## 12. Générer et comparer : légendes humaines vs légendes de VLM

**Étiquettes :** `lora`, `évaluation`
**Corps :**

`src/eval_lora.py` : 4 conditions × 23 phrases de test × 2 graines = 184 images, mêmes
phrases et mêmes graines partout. Scores CLIP (respect du texte, ressemblance aux vraies
photos), tests de Wilcoxon appariés, correction de Bonferroni, grille visuelle.

## 13. Application de démonstration Gradio

**Étiquettes :** `démo`
**Corps :**

`demo/app.py` : onglet 1 « légende ou score » avec choix du modèle et du niveau de
quantification ; onglet 2 « génération avec LoRA » (sans LoRA / humain / VLM normal /
VLM 4 bits) à phrase et graine identiques. Un seul modèle en mémoire à la fois.

## 14. Courte vidéo de démonstration

**Étiquettes :** `démo`, `documentation`
**Corps :**

Enregistrer `demo/video_demo.mp4` (30 à 60 s, quelques Mo) en suivant
`demo/scenario_video_demo.md` : légende en 4 bits, génération avec et sans LoRA,
mémoire GPU affichée. Versionner le fichier compressé, pas de `.mov` brut.

- [ ] Vidéo enregistrée
- [ ] Lue depuis le README

## 15. Documents de licence, fiche du modèle et réflexion éthique

**Étiquettes :** `documentation`
**Corps :**

`docs/LICENCES.md` (modèles, données, bibliothèques, images générées),
`docs/MODEL_CARD.md` (usage prévu, usages non prévus, limites connues),
`docs/ETHIQUE.md` (hallucinations, biais, personnes réelles, filtre de sécurité
désactivé, confiance dans un juge automatique, licences, impact environnemental).

## 16. Rapport final de 6 à 8 pages

**Étiquettes :** `rapport`
**Corps :**

`report/rapport_projet7.pdf` (source Markdown dans le même dossier) : introduction,
notions, données, méthode, résultats chiffrés et visuels, limites et éthique,
conclusion. Plus `docs/SOUTENANCE.md` pour la soutenance de 10 minutes.

- [x] Rapport rédigé
- [ ] Relecture et validation par l'équipe

---

## Script de création (à lancer quand `gh` est disponible)

```bash
#!/usr/bin/env bash
# Usage : bash docs/creer_issues.sh   (depuis la racine du dépôt)
set -e
REPO="doaemalak/VLMs-l-gers-pour-l-gender-ou-juger-des-images"

# étiquettes
for l in "données:d1a2f2" "modèles:0b3d6b" "quantification:7a4fbf" \
         "évaluation:c9770a" "lora:1a7f37" "démo:b5479a" \
         "documentation:6e7781" "rapport:8a1538"; do
  gh label create "${l%%:*}" --color "${l##*:}" --repo "$REPO" 2>/dev/null || true
done

new () {  # new "titre" "labels" "corps"
  gh issue create --repo "$REPO" --title "$1" --label "$2" --body "$3"
}

new "Mettre en place la structure du dépôt" "documentation" \
"Arborescence demandée par le sujet (notebooks/, src/, configs/, data/, results/, demo/, report/, docs/) + .gitignore excluant données et modèles lourds."

new "Télécharger Flickr8k et tirer le sous-ensemble de 500 images" "données" \
"data/download.py + configs/data.yaml : tirage de 500 images, graine 42, écriture de data/subset/subset.csv."

new "Rédiger la fiche des données" "données,documentation" \
"data/DATASHEET.md : source, contenu, sélection, préparation, licence, et ce qui n'est pas versionné."

new "Baseline : VLM 1 en précision normale" "modèles" \
"notebooks/02_baseline.ipynb : première référence sur les 500 images."

new "Charger les VLM en 8 bits et 4 bits" "modèles,quantification" \
"src/models.py : BitsAndBytesConfig ; exclusion de l'encodeur d'images (erreur cublasLt sur T4)."

new "Lancer les 6 configurations sur les mêmes images" "modèles,quantification,évaluation" \
"notebooks/03_modeles.ipynb : 2 modèles x 3 précisions, reprise après coupure."

new "Mesurer la mémoire GPU et le temps par image" "évaluation,quantification" \
"src/metrics.py : gpu_peak_gb(), model_size_gb() ; vérifier la limite de 12 Go."

new "Calculer BLEU-4, ROUGE-L et CIDEr" "évaluation" \
"src/metrics.py::caption_scores avec pycocoevalcap, contre les 5 légendes de référence."

new "Notebook d'évaluation : figures et exemples visuels" "évaluation" \
"notebooks/04_evaluation.ipynb : figure mémoire/CIDEr avec la ligne des 12 Go, exemples de légendes."

new "Préparer les données de la LoRA (option A)" "lora,données" \
"src/lora_data.py : photos de chiens, découpage 93/23, 3 jeux de légendes, metadata.jsonl."

new "Entraîner les 3 LoRA de Stable Diffusion 1.5" "lora" \
"src/train_lora.py : rang 8, 400 mises à jour, 0,19 % des paramètres, 13 min par LoRA sur T4."

new "Générer et comparer : légendes humaines vs légendes de VLM" "lora,évaluation" \
"src/eval_lora.py : 184 images, CLIP texte et photo, Wilcoxon apparié, Bonferroni."

new "Application de démonstration Gradio" "démo" \
"demo/app.py : onglet légende/score avec quantification, onglet génération avec LoRA."

new "Courte vidéo de démonstration" "démo,documentation" \
"Enregistrer demo/video_demo.mp4 (30-60 s) en suivant demo/scenario_video_demo.md."

new "Documents de licence, fiche du modèle et réflexion éthique" "documentation" \
"docs/LICENCES.md, docs/MODEL_CARD.md, docs/ETHIQUE.md."

new "Rapport final de 6 à 8 pages" "rapport" \
"report/rapport_projet7.pdf + docs/SOUTENANCE.md pour la soutenance de 10 minutes."

echo "16 issues créées."
```
