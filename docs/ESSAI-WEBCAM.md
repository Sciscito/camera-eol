# Essai sur une vraie caméra (15 minutes)

Le même code de détection et de calibration que la station, sur une webcam ou un téléphone, avec la mire affichée sur un écran. Un écran est plus plat qu'une feuille imprimée.

## Le plus simple : le parcours guidé au téléphone

```
python -m pip install pillow
python -m cameraeol.phone
```

Tout se passe en plein écran. ESPACE passe à la photo suivante et un dessin sous la mire montre le cadrage à prendre. À la fin, un QR code ouvre sur le téléphone une page servie par cet ordinateur, sur le réseau local. Chaque photo reçue est vérifiée aussitôt. Le calcul se lance ensuite avec la commande `photos` (2b) sur le dossier affiché en sortie.

Les étapes suivantes décrivent la même chose à la main.

## 1. Afficher la mire

```
python -m cameraeol.realcam target
```

La mire s'affiche en plein écran, un pixel d'image par pixel d'écran (Échap ou Q pour quitter). La taille d'une case vient des dimensions que l'écran déclare (EDID), en millimètres entiers : comme les pixels sont carrés, la largeur et la hauteur se recoupent et donnent le pas du pixel à mieux que 0,1 % sur un écran de 16 pouces. Elle est affichée sous la mire et relue par le calcul.

Si l'écran ne tourne pas à sa définition native, ou s'il déclare une taille fausse (fréquent sur les téléviseurs), le programme le dit : mesurer **10 cases** à la règle, diviser par 10 et ajouter `--square-mm 36.5` aux commandes. Cette taille sert aux mesures en millimètres. Les paramètres de la caméra n'en dépendent pas.

## 2a. Avec une webcam USB (une caméra qui peut regarder l'écran)

```
python -m cameraeol.realcam webcam
```

L'écran affiche la mire et, dessous, ce que voit la caméra. Déplacer la caméra devant l'écran et la tenir immobile. Une vue est gardée automatiquement (bip) quand la mire est immobile et que la vue apporte une zone ou un angle nouveaux. ESPACE garde une vue quand même, Q termine. Viser environ 24 vues, avec la mire dans les coins de l'image et inclinée de 20 à 40°.

La webcam intégrée d'un portable ne peut pas filmer son propre écran : dans ce cas, utiliser un deuxième écran ou passer au téléphone (2b).

## 2b. Avec un téléphone

Afficher la mire (étape 1), puis prendre 21 photos de l'écran, téléphone en paysage, toujours dans le même sens, objectif principal ×1, à une distance où la mire occupe environ la moitié de la largeur de l'image :

| Photos | Où se trouve la mire dans l'image | Téléphone |
|---|---|---|
| 9 | une par zone : grille 3 × 3 | à peu près de face |
| 8 | au centre | incliné d'environ 25 à 30° : haut, bas, gauche, droite, puis les 4 diagonales |
| 4 | une par coin | incliné d'environ 20° |

Les copier dans un dossier en **JPEG** (pas en HEIC), puis :

```
python -m cameraeol.realcam photos chemin/vers/photos
```

Une photo sur cinq est mise de côté pour la validation : le modèle doit prédire des images qu'il n'a jamais vues.

## 3. Lire le rapport

Le chemin de `rapport.html` s'affiche à la fin. On y trouve :

| Section | Ce qu'elle montre |
|---|---|
| Résultat | focale, centre optique, distorsion, chacun avec son incertitude, champ horizontal |
| Lignes droites | courbure des rangées de la mire avant et après correction |
| Confiance | couverture, erreur de reprojection, erreur sur les photos de validation, incertitudes. « Mesure à refaire » si un critère manque |
| Photos | chaque photo utilisée, son erreur, celles refusées et pourquoi |

## 4. Mesurer un objet

Poser un objet à plat contre l'écran (sur le plan de la mire), prendre une photo où la mire est visible, puis :

```
python -m cameraeol.realcam measure runs/webcam/calib photo.jpg --ref-mm 140 --name stylo
```

Cliquer les deux extrémités (`--points 4` pour un rectangle : les quatre coins). Le rapport compare la mesure calibrée, la mesure naïve (focale devinée, sans distorsion) et la règle. `--offset-mm` donne l'épaisseur de l'objet s'il dépasse du plan.

## Pièges connus

| Piège | Effet | Parade |
|---|---|---|
| Mise au point automatique | la focale change entre deux vues | la capture tente de la bloquer ; sinon viser toujours à la même distance |
| Reflet sur l'écran | coins perdus | baisser la lumière de la pièce, incliner un peu |
| Photos toutes de face au centre | « Mesure à refaire » (couverture, incertitude) | mire dans les coins, inclinée |
| Passage automatique en macro ou en ultra grand-angle quand on s'approche | deux objectifs mélangés, calibration fausse | couper le mode macro, rester à la même distance ; une photo prise avec un autre objectif est refusée (EXIF) |
| Téléphone retourné entre deux photos | le centre optique change de côté | l'orientation EXIF est ignorée, l'image est lue dans les axes du capteur ; garder quand même le même sens |
| Photos envoyées par messagerie | images réduites et recompressées | câble ou envoi en taille originale |
| Mise à l'échelle du téléphone (zoom numérique, mode portrait) | photos de tailles différentes, refusées | zoom ×1, mode photo standard |
