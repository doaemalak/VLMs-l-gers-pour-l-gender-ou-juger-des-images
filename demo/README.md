# Démo

Application Gradio à deux onglets (lancer depuis `notebooks/05_demo.ipynb` sur Colab, GPU T4) :

1. **Légende ou score** : charger une image, choisir le modèle (VLM 1 / VLM 2),
   le niveau de quantification (précision normale, 8 bits, 4 bits) et le mode.
   L'application affiche la réponse, le temps de calcul et la mémoire GPU.
2. **Génération avec LoRA (option A)** : écrire une phrase et générer une image
   avec Stable Diffusion 1.5, sans LoRA ou avec l'une des 3 LoRA. Avec la même
   phrase et la même graine, seule la LoRA change.

Un seul modèle est gardé en mémoire à la fois, pour rester sous 12 Go.
Les LoRA sont lues dans `results/lora/` (Google Drive).

```bash
python demo/app.py --share
```

## Vidéo de démonstration

Le sujet demande une « courte vidéo ». `video_demo.mp4` est à enregistrer en suivant
[`scenario_video_demo.md`](scenario_video_demo.md) : découpage seconde par seconde,
préparation pour éviter les temps de chargement, et commande `ffmpeg` de compression.

| Élément | État |
|---|---|
| `app.py` (2 onglets, choix de la quantification) | prêt |
| `scenario_video_demo.md` (scénario de tournage) | prêt |
| `video_demo.mp4` (28 s, 1280 px, sans son, 0,5 Mo) | versionnée |

**Contenu de la vidéo** (enregistrement réel sur Colab, GPU T4) :

| Temps | Ce qu'on voit |
|---|---|
| 0–3 s | Photo chargée, VLM 2 / 4 bits / Légende : lancement |
| 3–6 s | Légende produite et ligne d'informations (mémoire GPU max 2,68 Go) |
| 6–12 s | Même image avec le VLM 1 / 4 bits : autre légende, mémoire 4,42 Go |
| 12–15 s | Mode Score : le modèle répond « 7 » |
| 15–21 s | Onglet génération, phrase et LoRA « Sans LoRA » : lancement |
| 21–28 s | Image générée, puis plein écran |

La vidéo ne montre volontairement que la condition « Sans LoRA » de l'onglet 2 : la comparaison des trois LoRA est dans `results/lora/grille_generation.png` et dans le rapport. La démonstration demandée par le sujet (charger une image, obtenir une légende ou un score, avec choix du niveau de quantification) est couverte par l'onglet 1.


## Limite à rappeler pendant la démonstration

Le filtre de sécurité de Stable Diffusion est désactivé (il remplace parfois une image
par un carré noir, ce qui fausserait les scores). L'application accepte donc n'importe
quelle phrase : elle doit rester une démonstration en classe, pas un service ouvert.
Voir `docs/ETHIQUE.md`, section 4.
