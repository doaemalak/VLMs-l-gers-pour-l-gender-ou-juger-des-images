# Soutenance — 10 minutes

Le sujet impose une soutenance de 10 minutes (généralement suivie de questions).
Ce document donne le plan minute par minute, le contenu de chaque diapositive et
les réponses aux questions les plus probables du jury.

## Plan minute par minute

| Temps | Diapositive | Message à faire passer |
|---|---|---|
| 0:00 – 0:45 | 1. Titre et question | « Deux petits VLM, 3 précisions, 12 Go : qu'est-ce qu'on perd quand on quantifie ? » |
| 0:45 – 1:45 | 2. Le problème | Légender et juger des images coûte cher en humain ; un VLM le fait — mais il faut tenir dans 12 Go |
| 1:45 – 3:00 | 3. Protocole | 2 VLM × 3 précisions sur les **mêmes** 500 images (graine 42) ; option A retenue |
| 3:00 – 4:30 | 4. Résultats VLM | Tableau + figure mémoire/CIDEr : 12 Go respectés, mémoire ÷ 2,3, **effet sur la qualité dépend du modèle** |
| 4:30 – 5:15 | 5. Le piège de la vitesse | 8 bits = 4× plus lent sur T4 : la quantification n'accélère pas |
| 5:15 – 7:00 | 6. Option A | 3 LoRA, mêmes images, seules les légendes changent → +1,65 à +2,42 CLIP photo |
| 7:00 – 7:45 | 7. Grille visuelle | Montrer la grille « même phrase, même graine » : effet réel mais subtil |
| 7:45 – 8:45 | 8. Limites et éthique | Hallucinations, biais, filtre de sécurité, quantification partielle, 23 phrases |
| 8:45 – 9:30 | 9. Conclusion | SmolVLM 4 bits = meilleur compromis ; légendes de VLM utilisables avec relecture |
| 9:30 – 10:00 | 10. Démo en direct (30 s) | 1 image → légende en 4 bits, puis 1 génération avec/sans LoRA |

**Si le temps manque**, sacrifier la diapositive 5 (vitesse) et raccourcir la 7.
Ne jamais sacrifier la 8 (limites et éthique) : c'est explicitement demandé.

## Diapositives à préparer (10 à 12 maximum)

1. **Titre** — projet 7, option A, noms de l'équipe.
2. **Problème** — schéma : image → VLM → texte ; contrainte 12 Go.
3. **Protocole** — un schéma en 3 blocs : 500 images → 6 configurations → CIDEr ;
   puis 93 photos de chiens → 3 jeux de légendes → 3 LoRA → 184 images.
4. **Tableau des 6 configurations** (copier `results/tableau_comparatif.csv`).
5. **Figure mémoire/CIDEr** (`results/memoire_score.png`), avec la ligne 12 Go.
6. **Tableau LoRA** (4 conditions, CLIP texte, CLIP photo, p-value).
7. **Grille** (`results/lora/grille_generation.png`) — zoom sur une ligne.
8. **Limites et éthique** — 5 puces courtes.
9. **Conclusion** — 3 phrases.
10. **Démo** — capture d'écran de l'application + lien si possible.

## Démonstration en direct (30 s) — à préparer avant

1. Ouvrir l'application la veille et **la laisser chauffer** : le premier clic
   télécharge le modèle (plusieurs minutes). Ne jamais découvrir ça devant le jury.
2. Onglet « Légende ou score » : charger une photo de chien, choisir **VLM 2 /
   4 bits / Légende**, cliquer, commenter la légende et la mémoire affichée (2,7 Go).
3. Onglet « Génération avec LoRA » : phrase identique, graine 0, montrer
   « Sans LoRA » puis « LoRA légendes humaines ».
4. **Plan B obligatoire** : si le réseau ou le GPU tombe, montrer la vidéo
   `demo/video_demo.mp4` (si elle ne suffit pas : les captures de la grille).

## Réponses aux questions les plus probables

**« Pourquoi le 8 bits est-il plus lent que le 16 bits ? »**
La quantification réduit la mémoire, pas le nombre d'opérations : chaque poids
4/8 bits doit être déquantifié avant la multiplication, et le T4 n'a pas de
cœurs adaptés à ces formats. Le 4 bits s'en sort mieux que le 8 bits chez nous
parce que bitsandbytes utilise un autre noyau (NF4 + calcul float16).

**« Votre quantification est-elle complète ? »**
Non, et c'est assumé : seul le modèle de langage est quantifié, l'encodeur
d'images reste en float16 (la multiplication 8 bits plante sur le T4, erreur
`cublasLt`). Nos chiffres **sous-estiment** donc le gain de mémoire possible.

**« Pourquoi ne pas avoir affiné le VLM ? »**
Le sujet l'interdit (« ne pas affiner complètement un VLM ») et 93 images ne
justifieraient pas un affinage. Nous faisons de l'inférence seule, plus une
adaptation légère (LoRA) côté générateur d'images.

**« Les légendes du VLM valent-elles les légendes humaines ? »**
Nous ne l'affirmons pas. L'écart est de 0,32 point CLIP, non significatif après
correction de Bonferroni, sur 23 phrases et 2 graines. C'est une **tendance**
compatible avec « aussi bien », pas une preuve.

**« Pourquoi des chiens ? »**
Domaine cohérent (le sujet demande de ne pas mélanger les styles), facile à
juger visuellement, et cela évite d'entraîner un générateur sur des visages de
personnes réelles.

**« Que mesure exactement le CLIP score ? »**
Une similarité cosinus entre deux vecteurs (image, texte), ×100. Il est
sensible au style et au contenu général, mais peu fiable sur les détails
(nombre d'objets, couleurs exactes).

**« Pourquoi le filtre de sécurité est-il désactivé ? »**
Il remplace parfois une image par un carré noir, ce qui fausserait les scores.
Nos phrases d'évaluation sont contrôlées ; la démo reste une démonstration en
classe et la licence OpenRAIL-M encadre les usages.

**« Comment sait-on que les 3 LoRA sont vraiment différentes ? »**
Même graine, mêmes images, seul le texte change : le notebook 06 compare les
écarts de loss et les écarts de poids deux à deux pour le vérifier.

**« Pourquoi le CIDEr du VLM 1 chute-t-il en 8 bits ? »**
Nous l'observons sans l'expliquer avec certitude (mentionné dans la fiche du
modèle) : le noyau 8 bits de bitsandbytes sur ce modèle produit des sorties plus
pauvres, alors que le 4 bits (NF4) se comporte mieux. Une étude dédiée serait
nécessaire.

**« Reproductibilité ? »**
Graine 42 partout, génération sans échantillonnage (`do_sample=False`),
paramètres dans `configs/`, commandes dans le README, notebooks numérotés dans
l'ordre de travail, résultats déjà faits sautés en cas de reprise.
