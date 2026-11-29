# Rapport final

Rapport de **6 à 8 pages** : `rapport_projet7.pdf` (7 pages), rédigé en Markdown dans
`rapport_projet7.md` et converti en PDF avec une feuille de style `style.css`.

## Régénérer le PDF

```bash
cd report
pandoc rapport_projet7.md -o rapport_projet7.pdf \
       --pdf-engine=weasyprint --css=style.css --metadata lang=fr
```

Dépendances : `pandoc` et `weasyprint` (`brew install pandoc weasyprint` sur macOS,
`apt install pandoc weasyprint` sur Debian/Ubuntu).

## Plan (conforme à celui proposé par le sujet)

1. Introduction et problématique (question de recherche, contrainte des 12 Go, option A)
2. Notions mobilisées (VLM, quantification, LoRA, CLIP, CIDEr, Wilcoxon)
3. Données (Flickr8k 500 images, sous-ensemble chiens 93/23, licences)
4. Méthode (2 VLM × 3 précisions, quantification partielle assumée, protocole LoRA)
5. Résultats (tableau des 6 configurations, figure mémoire/CIDEr, tableau LoRA, grille,
   lecture statistique avec correction de Bonferroni)
6. Limites et réflexion éthique (hallucinations, biais, personnes réelles, filtre de
   sécurité, juge automatique, limites méthodologiques, impact environnemental)
7. Conclusion et reproductibilité

## À vérifier avant de rendre

- [ ] Les 3 chiffres du rapport sont bien ceux des runs (tableau 5.1 et 5.2) — ils
      viennent du `README.md` et de `docs/MODEL_CARD.md`, eux-mêmes issus des
      `results/captions/*.json` enregistrés sur Google Drive
- [ ] Les figures s'affichent (`results/memoire_score.png`, `results/lora/grille_generation.png`)
- [ ] Le titre et les noms de l'équipe sont renseignés (page 1)
- [ ] Relecture orthographique
- [ ] Soutenance préparée : `docs/SOUTENANCE.md`

## Soutenance

Le plan minute par minute, les diapositives à préparer et les réponses aux questions
probables du jury sont dans [`../docs/SOUTENANCE.md`](../docs/SOUTENANCE.md).
