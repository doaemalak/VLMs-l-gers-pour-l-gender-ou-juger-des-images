::: cover
![](figures/logo_emsi.png){.logo}

::: cadre
**Cycle Ingénieur — 5^ème^ Année**

**Filière : IA & Data**
:::

::: genre
Rapport de projet
:::

::: theme
**Sous le thème**

::: titre
Petits modèles vision-langage pour légender ou évaluer automatiquement des images
:::

Deux petits VLM comparés en précision normale, 8 bits et 4 bits, puis des légendes de VLM pour entraîner une LoRA de Stable Diffusion (option A)
:::

::: module
Projet 7 — IA générative visuelle
:::

::: equipe
**Réalisé par :** Doae Malak Moumen, Younes El Bachiri et Mohammed Fifani

**Encadré par :** Pr. Mohammed El Hassouni

**Date :** Décembre 2026

**Code :** <https://github.com/doaemalak/VLMs-l-gers-pour-l-gender-ou-juger-des-images>
:::

::: annee
Année Universitaire 2026 – 2027
:::
:::

# Sommaire

::: sommaire
:::

# Résumé {.flow}

Deux petits modèles vision-langage (Qwen2.5-VL-3B et SmolVLM) sont
comparés en précision normale, 8 bits et 4 bits sur 500 images Flickr8k ; leurs légendes
servent ensuite à entraîner une LoRA de Stable Diffusion 1.5, comparée à des légendes
humaines. Toutes les configurations tiennent sous 12 Go ; SmolVLM en 4 bits offre le
meilleur compromis (2,68 Go, CIDEr 0,917) ; les légendes produites par le VLM entraînent
une LoRA utile (+1,65 à +2,42 points de ressemblance aux vraies photos).

# 1. Introduction et problématique

Dans un projet d'IA générative visuelle, deux tâches reviennent sans cesse et sont
habituellement confiées à des humains : **décrire** des images — pour constituer un jeu
d'entraînement — et **juger** des images générées — pour savoir si la génération est
réussie. Un modèle vision-langage (VLM) sait faire les deux : il lit une image et produit
du texte.

La difficulté est matérielle. Le sujet impose de tenir sur **Google Colab ou Kaggle avec
12 Go de VRAM au maximum**, ce qui interdit les grands modèles. La parade est la
**quantification** : on stocke les poids du modèle sur 8 bits ou 4 bits au lieu de 16, au
prix d'une éventuelle perte de qualité qu'il faut mesurer.

## Question de recherche

1. Comment se comportent **deux petits VLM** (Qwen2.5-VL-3B et SmolVLM) en précision
   normale, en 8 bits et en 4 bits, sur les mêmes images, pour **légender** ?
2. Les légendes produites par un VLM — y compris quantifié en 4 bits — sont-elles **assez
   bonnes pour entraîner une LoRA** de génération d'images, comparées à des légendes
   écrites par des humains ?

## Options du sujet

Le sujet proposait **A** (utiliser les légendes du VLM pour entraîner une LoRA) et **B**
(comparer le jugement du VLM à celui d'humains). Nous avons retenu l'**option A**, plus
informative : elle ne se contente pas de noter les légendes, elle les met à l'épreuve d'un
usage réel. L'option B reste disponible dans le code (`src/judge.py`, mode « Score » de la
démonstration) mais n'a pas été évaluée avec des juges humains.

# 2. Notions mobilisées {.flow}

**VLM (modèle vision-langage).** Un modèle composé d'un encodeur d'images et d'un modèle
de langage. L'image est découpée en petits blocs (*patches*) projetés dans l'espace du
langage, puis le modèle génère du texte conditionné par ces blocs. Nous faisons uniquement
de l'**inférence** : le sujet demande explicitement de ne pas affiner complètement un VLM.

**Quantification.** On remplace les poids float16 par des nombres codés sur 8 bits ou 4
bits (format NF4 pour le 4 bits), avec une constante d'échelle par groupe de poids. La
mémoire diminue d'un facteur 2 à 4, mais chaque multiplication devient une déquantification
suivie d'un calcul : le gain de vitesse n'est pas garanti a priori.

![**Figure 1** — La quantification porte sur le seul modèle de langage : l'encodeur
d'images reste en float16 (la multiplication 8 bits y échouait sur le T4). En bas, la
conséquence attendue sur la mémoire : 2 octets par poids en 16 bits, 1 en 8 bits, 0,5 en
4 bits.](figures/fig_quantification.png){width=80%}

**LoRA (Low-Rank Adaptation).** On n'entraîne pas le modèle de génération complet : on
ajoute à ses couches d'attention de petites matrices de rang faible, seules entraînées.
Le fichier produit pèse quelques mégaoctets, l'entraînement tient sur un GPU modeste, et
le modèle de base n'est jamais modifié.

**CLIP score.** CLIP place images et textes dans un même espace vectoriel. On mesure la
similarité cosinus entre l'image générée et (a) la phrase demandée — *respect du texte* —
et (b) la vraie photo décrite par cette phrase — *ressemblance au style appris*. Le score
est multiplié par 100 par convention.

**CIDEr.** Mesure classique de légendage : elle compare les n-grammes de la légende
produite à cinq légendes de référence en les pondérant par leur rareté (TF-IDF), ce qui
valorise les mots informatifs plutôt que les mots fréquents.

**Test de Wilcoxon apparié.** Les images générées partagent la même phrase et la même
graine entre conditions : les scores sont appariés. Le test de Wilcoxon compare les paires
image par image et indique si l'écart observé est compatible avec le hasard.

# 3. Données {.flow}

**Jeu principal : Flickr8k** (Kaggle `adityajn105/flickr8k`), environ 8 000 images
associées chacune à cinq légendes humaines, ce qui fournit une référence pour chaque
image. Le sujet recommande un sous-ensemble de 500 à 2 000 images : nous en tirons **500
au hasard avec la graine 42**, identiques pour toutes les configurations — condition
indispensable pour que la comparaison 16/8/4 bits porte sur le même contenu. Le tirage est
refait par le script `data/download.py` ; le jeu d'images n'est pas déposé dans Git.

Chaque VLM reçoit l'image redimensionnée à la taille qu'il attend (côté long 448 px pour
Qwen2.5-VL, 384 px pour SmolVLM), en conservant les proportions.

**Sous-ensemble pour la LoRA.** Une LoRA apprise sur 500 images hétérogènes n'apprendrait
rien de net : le sujet demande un domaine cohérent. Nous gardons donc les images dont **au
moins 3 des 5 légendes humaines** contiennent *dog, dogs, puppy* ou *puppies* : 116 photos
de chiens, réparties en **93 pour l'entraînement et 23 pour le test**. Les 23 images de
test ne servent jamais à l'entraînement : leurs légendes humaines deviennent les **phrases
de test** de l'étape de génération. Le thème « chien » a aussi un avantage éthique : il
évite d'apprendre des visages de personnes.

**Licences.** Flickr8k est réservé à la recherche et à l'enseignement, non commercial ;
les photos restent la propriété de leurs auteurs. Chaque modèle a sa licence (Qwen
Research License pour Qwen2.5-VL, Apache 2.0 pour SmolVLM, CreativeML OpenRAIL-M pour
Stable Diffusion 1.5, MIT pour CLIP), détaillée dans `docs/LICENCES.md`.

# 4. Méthode {.flow}

![**Figure 2** — Les deux protocoles. **A.** Les six configurations (2 VLM × 3 précisions)
légendent les mêmes 500 images ; on mesure le CIDEr, la mémoire GPU et le temps par image.
**B.** Option A : les 93 photos d'entraînement reçoivent trois jeux de légendes (humaines,
VLM 2 normal, VLM 2 4 bits) qui entraînent trois LoRA ; les 23 phrases de test, jamais
vues, servent à générer 184 images, notées par CLIP.](figures/fig_protocole.png){width=68%}

## 4.1 Deux VLM, trois précisions

| | VLM 1 | VLM 2 |
|---|---|---|
| Identifiant | Qwen/Qwen2.5-VL-3B-Instruct | HuggingFaceTB/SmolVLM-Instruct |
| Paramètres | ≈ 3,8 milliards | ≈ 2,2 milliards |
| Taille d'image | 448 px | 384 px |

Chaque modèle est chargé trois fois (float16, 8 bits, 4 bits) et légende les 500 mêmes
images. La consigne est identique partout : « Describe this image in one sentence. », avec
40 nouveaux tokens au maximum et une génération **sans hasard** (`do_sample=False`) pour
que les résultats soient reproductibles. Entre deux configurations, le modèle est déchargé
et la mémoire GPU libérée, pour que chaque mesure de mémoire soit propre.

**La quantification est partielle, et c'est assumé** (figure 1) : seul le modèle de
langage est quantifié, l'encodeur d'images reste en float16, car la multiplication 8 bits
de bitsandbytes échoue sur l'encodeur d'images de ces modèles sur le T4 (erreur
`cublasLt`). Les étiquettes « 8 bits » et « 4 bits » désignent donc une quantification du
seul décodeur de texte, ce qui **sous-estime** le gain de mémoire réellement atteignable.
Nous préférons l'annoncer plutôt que de laisser croire à une quantification complète.

Trois mesures sont relevées : la **mémoire GPU maximale**
(`torch.cuda.max_memory_allocated`), le **temps par image** et le **CIDEr** contre les cinq
légendes de référence. Le code calcule aussi BLEU-4 et ROUGE-L ; nous retenons le CIDEr
comme indicateur principal, mieux adapté à plusieurs références par image.

## 4.2 Option A : trois LoRA, une seule variable

Le protocole isole une seule variable : **la source des légendes**. Les 93 mêmes images,
les mêmes réglages, la même graine. Trois jeux de légendes : **humaines** (référence
Flickr8k), **VLM 2 normal**, **VLM 2 4 bits** — SmolVLM est choisi parce qu'il est le
moins sujet aux inventions dans nos exemples et que sa quantification est gratuite en
qualité. Trois LoRA de Stable Diffusion 1.5 : rang 8, taux d'apprentissage 1e-4,
512 × 512, 400 mises à jour de 4 images (≈ 17 passages sur les 93 photos), graine 42 —
soit 1,59 M paramètres entraînés sur 861 M (**0,19 %**), 13 minutes et 4,45 Go de mémoire
GPU par LoRA.

Vient ensuite la génération de **184 images** : 23 phrases de test jamais vues × 2 graines
× 4 conditions (sans LoRA, LoRA humain, LoRA VLM normal, LoRA VLM 4 bits). Mêmes phrases
et mêmes graines partout ; seule la LoRA change. Deux scores CLIP par image, puis tests de
Wilcoxon appariés entre conditions.

# 5. Résultats {.flow}

## 5.1 Qualité, mémoire et vitesse des six configurations

| Modèle | Précision | Mémoire GPU max (Go) | Temps / image (s) | CIDEr |
|---|---|---|---|---|
| VLM 1 (Qwen2.5-VL-3B) | normale | 7,05 | 0,90 | 0,844 |
| VLM 1 | 8 bits | 4,48 | 3,75 | 0,667 |
| VLM 1 | 4 bits | 4,42 | 1,32 | 0,746 |
| VLM 2 (SmolVLM) | normale | 6,14 | 1,44 | 0,859 |
| VLM 2 | 8 bits | 4,20 | 2,46 | 0,894 |
| VLM 2 | 4 bits | 2,68 | 1,60 | 0,917 |

: Tableau 1 — 500 images Flickr8k, GPU T4 de Colab. La limite imposée par le sujet est de 12 Go.

![**Figure 3** — Mémoire GPU maximale (à gauche) et qualité des légendes (CIDEr, à droite)
selon la précision. La ligne pointillée rouge est la limite de 12 Go.](../results/memoire_score.png){width=66%}

**La contrainte matérielle est respectée partout** : la configuration la plus gourmande
(VLM 1 en précision normale) utilise 7,05 Go, soit 59 % du budget de 12 Go.

**La quantification réduit fortement la mémoire** : −37 % pour le VLM 1 en 4 bits
(7,05 → 4,42 Go) et −56 % pour le VLM 2 en 4 bits (6,14 → 2,68 Go, divisée par 2,3).

**Le gain de vitesse n'est pas acquis**, contrairement à l'intuition : le VLM 1 en 8 bits
est **quatre fois plus lent** que sa version normale (3,75 s contre 0,90 s). La
quantification réduit la mémoire mais ajoute des opérations de déquantification ; sur un
GPU T4 sans cœurs adaptés, ce surcoût se paie.

**L'effet sur la qualité dépend du modèle** : le VLM 1 **perd** en qualité (CIDEr 0,844 →
0,667 en 8 bits, soit −21 %), tandis que le VLM 2 **ne perd rien** (0,859 → 0,894 en
8 bits → 0,917 en 4 bits). On ne peut donc pas conclure « la quantification abîme les
VLM », seulement « elle peut abîmer certains VLM ». Le VLM 2 en 4 bits est à la fois le
plus économe (2,68 Go) et le mieux noté (0,917) : c'est le choix recommandé.

## 5.2 Des légendes de VLM suffisent-elles pour entraîner une LoRA ?

| Condition | CLIP texte | Ressemblance aux vraies photos | Écart vs sans LoRA | p (Wilcoxon) |
|---|---|---|---|---|
| Sans LoRA | 28,62 | 76,97 | — | — |
| LoRA légendes humaines | 28,53 | **79,38** | +2,42 | 0,0006 |
| LoRA légendes VLM 2 normal | 28,37 | **79,06** | +2,10 | 0,017 |
| LoRA légendes VLM 2 4 bits | 28,52 | **78,62** | +1,65 | 0,045 |

: Tableau 2 — 184 images générées, scores CLIP ViT-L/14. « Sans LoRA » est Stable Diffusion 1.5 d'origine.

![**Figure 4** — Les deux scores CLIP des quatre conditions. À gauche, la ressemblance aux
vraies photos progresse pour les trois LoRA ; à droite, le respect du texte reste stable
(écarts inférieurs à 1 %).](figures/fig_lora.png){width=64%}

![**Figure 5** — Deux lignes sur les quatre de la grille de génération : même phrase, même
graine, seule la LoRA change. Colonne « vraie photo » à gauche, puis les quatre conditions.
Sans LoRA, l'image ne reprend pas le style des photos d'entraînement ; les trois LoRA s'en
rapprochent.](figures/grille_2lignes.png){width=60%}

**Les trois LoRA apprennent bien le style visé.** La ressemblance aux vraies photos
progresse de +1,65 à +2,42 points, et l'effet est visible sur la grille (figure 5) : le
pelage, les couleurs et le cadrage se rapprochent des photos de référence. L'effet reste
**subtil à l'œil** — le modèle produit bien un chien dans tous les cas — c'est exactement
ce que mesure le score « ressemblance aux vraies photos ».

**Le respect du texte n'est pas dégradé** : le CLIP texte reste entre 28,37 et 28,53
contre 28,62 sans LoRA, soit un écart inférieur à 1 %. Les LoRA n'ont donc pas « oublié »
la consigne en apprenant le style — le risque classique du surapprentissage sur 93 images.

**Les légendes du VLM valent presque les légendes humaines** : 0,32 point d'écart entre
LoRA humaine (79,38) et LoRA VLM normal (79,06), très inférieur à l'écart de chacune avec
le modèle sans LoRA. En 4 bits, la LoRA conserve l'essentiel du gain (78,62, soit 68 % du
gain obtenu avec des légendes humaines), avec une légère baisse.

**Prudence statistique.** Chaque LoRA est comparée au modèle sans LoRA sur deux mesures,
soit six tests au total : au seuil de 0,05, un test sur vingt est faux par construction.
Après **correction de Bonferroni** (seuil 0,008), seule la comparaison LoRA humaine / sans
LoRA reste significative ; les deux autres sont des **tendances**. Nous ne concluons donc
pas que les légendes du VLM « égalent » les légendes humaines : nous constatons qu'aucune
différence significative n'apparaît sur 23 phrases et 2 graines.

## 5.3 Démonstration interactive

L'application Gradio (`demo/app.py`) tient dans une page : un onglet « Légende ou score »
avec choix du modèle et du niveau de quantification, un onglet « Génération avec LoRA » à
phrase et graine identiques. Un seul modèle est gardé en mémoire à la fois, pour rester
sous 12 Go. La démonstration est enregistrée dans `demo/video_demo.mp4` (28 s) ; la figure 6
en montre quatre images clés.

![**Figure 6** — Captures extraites de la vidéo de démonstration (GPU T4). (a) et (b) : la
même image légendée par les deux VLM en 4 bits, avec la mémoire GPU et le temps affichés ;
(c) : le mode Score, option B non évaluée ; (d) : une image générée par Stable Diffusion
1.5 sans LoRA. Les valeurs de mémoire affichées ici (3,85 et 4,23 Go) sont celles de la
session de démonstration, supérieures aux maxima du tableau 1 (2,68 et 4,42 Go).](figures/fig_demo.png){width=52%}

# 6. Limites et réflexion éthique {.flow}

**Hallucinations.** Un VLM décrit parfois ce qui n'est pas dans l'image : le VLM 1 a
inventé un enfant « déguisé en Père Noël » puis « en super-héros » ; le VLM 2 a écrit
« sandstorm » pour un peu de poussière. En option A, une légende fausse devient une vérité
d'entraînement : l'erreur se propage dans toutes les images générées. D'où notre
recommandation d'une **relecture humaine d'un échantillon** avant tout entraînement.

**Biais.** Les VLM et Stable Diffusion ont appris sur des données d'Internet et
reproduisent des stéréotypes (genre, âge, origine). Les légendes humaines de Flickr8k ont
les leurs. Le choix des photos de chiens limite les biais liés aux personnes pour la LoRA,
mais l'onglet « Légende » de la démonstration reste exposé à ces biais sur des images de
personnes.

**Personnes réelles et vie privée.** Les photos Flickr8k montrent des personnes qui n'ont
pas consenti à servir à l'entraînement d'un générateur. Nous n'entraînons aucune LoRA sur
des personnes et ne déposons pas le jeu d'images dans Git. Seules quelques photos y
figurent, à titre d'illustration pédagogique : quatre photos de chiens dans la grille de
résultats, et trois photos dans la vidéo de la présentation, dont deux montrent des
personnes. Elles sont mentionnées dans `docs/LICENCES.md`.

**Filtre de sécurité désactivé.** Pour l'évaluation et la démonstration, le filtre de
sécurité de Stable Diffusion est désactivé : il remplace parfois à tort une image par un
carré noir, ce qui fausserait les scores. C'est acceptable sur nos phrases contrôlées
(légendes de chiens) mais l'application accepte n'importe quelle phrase : elle doit rester
une démonstration en classe, pas un service ouvert. La licence OpenRAIL-M encadre par
ailleurs les usages.

**Le juge automatique n'est pas neutre.** Nous évaluons les images avec CLIP, qui voit mal
les détails (nombre d'objets, couleurs) et a ses propres biais. Nos conclusions sont donc
présentées avec tests statistiques et corrections, et signalées comme des tendances quand
elles ne résistent pas à la correction.

**Limites méthodologiques.** (i) Quantification partielle : seuls les gains de mémoire du
décodeur sont mesurés. (ii) Petite évaluation de la LoRA : 23 phrases, 2 graines, un seul
entraînement par LoRA — un écart de 0,3 point CLIP n'est pas interprétable. (iii) Une seule
mesure de légendage (CIDEr) est commentée. (iv) L'option B n'a pas été évaluée, faute de
jugements humains collectés.

**Impact environnemental.** La quantification divise la mémoire par 2,3 au mieux, ce qui
rend le projet exécutable sur un GPU gratuit ; la LoRA n'entraîne que 0,19 % des paramètres
(13 minutes par version). Les notebooks reprennent après coupure et sautent les étapes
déjà faites, pour éviter de relancer des calculs.

# 7. Conclusion et reproductibilité {.flow}

Sur la première question : deux petits VLM tiennent largement dans 12 Go (7,05 Go au pire),
la quantification en 4 bits divise la mémoire par 1,6 à 2,3, mais son effet sur la qualité
**dépend du modèle** — perte nette pour Qwen2.5-VL en 8 bits, aucune perte pour SmolVLM. Le
meilleur compromis mesuré est **SmolVLM en 4 bits** : 2,68 Go et le meilleur CIDEr (0,917).
Le gain de vitesse, souvent attendu, n'est pas au rendez-vous sur un T4.

Sur la seconde question : des légendes produites par un VLM permettent d'entraîner une
**LoRA utile**. Les trois LoRA rapprochent les images générées du style des photos réelles
(+1,65 à +2,42 points CLIP photo) sans dégrader le respect du texte, et aucune différence
significative n'apparaît entre légendes humaines et légendes de VLM normal. En 4 bits,
l'essentiel du bénéfice est conservé. Autrement dit, **la quantification d'un petit VLM est
un moyen viable de produire des légendes d'entraînement à coût quasi nul** — sous réserve
d'un contrôle humain d'un échantillon, à cause des hallucinations.

Le prolongement naturel est l'option B : faire noter les images générées par les deux VLM
et comparer ces notes à celles d'humains (corrélation de Spearman). Le code est en place
(`src/judge.py`, `metrics.correlation`) ; il ne manque que la collecte des notes humaines.

**Reproductibilité.** Tout est relançable sur Colab (GPU T4) : `notebooks/01_donnees.ipynb`
tire les 500 images (graine 42), `02_baseline` puis `03_modeles` les six configurations,
`04_evaluation` les figures, `06_lora` l'option A et `05_demo` l'application Gradio ; les
paramètres sont dans `configs/` et les commandes dans le `README.md`.
