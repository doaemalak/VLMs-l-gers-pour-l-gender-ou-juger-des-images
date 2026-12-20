# Scénario de la vidéo de démonstration

Le sujet demande « une application simple et **courte vidéo** ». Ce fichier décrit la
vidéo à enregistrer (`demo/video_demo.mp4`, 45 à 60 s, quelques Mo). Il ne reste qu'à
lancer Colab et à suivre les prises de vue.

## Avant d'enregistrer (10 minutes de préparation)

1. Ouvrir `notebooks/05_demo.ipynb` sur Colab, GPU T4, monter Google Drive.
2. Lancer `!python demo/app.py --share`.
3. **Cliquer une fois sur « Lancer »** dans l'onglet 1 et **une fois sur « Générer »**
   dans l'onglet 2 : le premier appel télécharge les modèles (plusieurs minutes).
   Attendre que ce soit terminé, sinon la vidéo montre des barres de chargement.
4. Préparer deux images de test dans le navigateur (une photo de chien avec une
   personne, une photo de chien seule) pour le glisser-déposer.
5. Résolution 1080p, curseur visible, pas de barre d'onglets personnels à l'écran.

## Variante sans accès au Drive (LoRA indisponibles)

Les 3 LoRA sont sur le Drive de l'auteur des runs. Sans eux, toute la démonstration
reste faisable **sauf** le choix de la LoRA dans l'onglet 2 (« Sans LoRA » marche :
il ne charge aucun fichier du Drive). Aucun Kaggle n'est nécessaire.

Dans une cellule Colab (GPU T4) :

```python
!git clone https://github.com/doaemalak/VLMs-l-gers-pour-l-gender-ou-juger-des-images.git
%cd VLMs-l-gers-pour-l-gender-ou-juger-des-images
!pip install -q -r requirements.txt
!pip uninstall -y -q torchao      # préinstallé sur Colab, incompatible avec peft
!python demo/app.py --share
```

Découpage à tourner alors (45 s) :

| Temps | Écran | Action |
|---|---|---|
| 0–4 s | Onglet « Légende ou score » | « Projet 7 : deux petits VLM, trois précisions, 12 Go maximum. » |
| 4–18 s | Charger une photo, garder **VLM 2 / 4 bits / Légende**, cliquer *Lancer* | La légende s'affiche ; lire la ligne d'informations (temps, mémoire) |
| 18–28 s | Même image, **VLM 1 / Précision normale**, cliquer | Comparer la mémoire affichée avec celle du 4 bits |
| 28–34 s | Mode **Score**, cliquer | Le modèle répond par une note (option B) |
| 34–46 s | Onglet 2, **Sans LoRA**, graine 0, cliquer *Générer* | L'image apparaît |
| 46–50 s | (option) `results/lora/grille_generation.png` | « La comparaison des 3 LoRA est dans la grille. » |

À ne pas filmer : le code Colab, les onglets du navigateur, les logs qui défilent.

## Découpage (60 s)

| Temps | Écran | Ce qu'on voit / ce qu'on dit |
|---|---|---|
| 0 – 5 s | Titre du navigateur + onglet 1 | « Projet 7 : deux petits VLM pour légender ou évaluer des images. » |
| 5 – 15 s | Glisser une photo, choisir **VLM 2 / 4 bits / Légende**, cliquer | « Une image, une légende, en 4 bits : 2,7 Go de mémoire GPU au lieu de 6,1. » |
| 15 – 22 s | Résultat + ligne d'informations (modèle, temps, mémoire) | Lire la légende produite, montrer la mémoire affichée |
| 22 – 32 s | Passer en **VLM 1 / 8 bits**, même image | « Même image, autre modèle, 8 bits : la légende change, la mémoire aussi. » |
| 32 – 38 s | Passer en mode **Score** | « Le même modèle peut aussi noter une image — c'est l'option B, non évaluée ici. » |
| 38 – 50 s | Onglet 2, phrase fixe, graine 0, **Sans LoRA** puis **LoRA légendes humaines** | « Même phrase, même graine : seule la LoRA change. » |
| 50 – 58 s | Comparer les deux images côte à côte | « La LoRA rapproche l'image du style des photos d'entraînement. » |
| 58 – 60 s | Retour au README | « Tout est relançable depuis le dépôt. » |

## Après l'enregistrement

```bash
# compresser pour rester sous quelques Mo (H.264, 720p suffit pour une démo)
ffmpeg -i brut.mov -vf "scale=1280:-2" -c:v libx264 -crf 28 -preset slow \
       -an demo/video_demo.mp4
ls -lh demo/video_demo.mp4
```

- [ ] Fichier < 10 Mo, versionné dans Git (le `.gitignore` n'exclut que les `.mov`/`.avi`)
- [ ] Lu depuis le `README.md` et `demo/README.md`
- [ ] Aucune donnée personnelle visible à l'écran

## Si la démo ne peut pas être enregistrée

Utiliser à la place `results/lora/grille_generation.png` (résultats) et une capture
d'écran statique de l'application, en le signalant honnêtement dans le rapport : une
vidéo absente coûte moins de points qu'une vidéo qui ne correspond pas au code.
