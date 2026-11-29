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
| `video_demo.mp4` (30 à 60 s, < 10 Mo) | à enregistrer |

En attendant la vidéo, les résultats visuels sont dans
`results/lora/grille_generation.png` et `results/memoire_score.png`.

## Limite à rappeler pendant la démonstration

Le filtre de sécurité de Stable Diffusion est désactivé (il remplace parfois une image
par un carré noir, ce qui fausserait les scores). L'application accepte donc n'importe
quelle phrase : elle doit rester une démonstration en classe, pas un service ouvert.
Voir `docs/ETHIQUE.md`, section 4.
