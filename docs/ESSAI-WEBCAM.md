# Essai sur une vraie caméra (15 minutes)

Le même code de détection et de calibration que la station, sur une webcam ou un téléphone, avec la mire affichée sur un écran. Un écran est plus plat qu'une feuille imprimée.

## 1. Afficher la mire et mesurer une case

```
python -m cameraeol.realcam target
```

La mire s'affiche en plein écran (Échap ou Q pour quitter). Mesurer **une case** à la règle, en millimètres, et noter la valeur (exemple : 36,5). Elle sert aux mesures en millimètres. Les paramètres de la caméra n'en dépendent pas.

## 2a. Avec une webcam USB (une caméra qui peut regarder l'écran)

```
python -m cameraeol.realcam webcam --square-mm 36.5
```

L'écran affiche la mire et, dessous, ce que voit la caméra. Déplacer la caméra devant l'écran et la tenir immobile. Une vue est gardée automatiquement (bip) quand la mire est immobile et que la vue apporte une zone ou un angle nouveaux. ESPACE garde une vue quand même, Q termine. Viser environ 24 vues, avec la mire dans les coins de l'image et inclinée de 20 à 40°.

La webcam intégrée d'un portable ne peut pas filmer son propre écran : dans ce cas, utiliser un deuxième écran ou passer au téléphone (2b).

## 2b. Avec un téléphone

Afficher la mire (étape 1), prendre 20 à 25 photos de l'écran : mire dans chaque zone de l'image (coins compris), de face et inclinée, sans reflet. Les copier dans un dossier en **JPEG** (pas en HEIC), puis :

```
python -m cameraeol.realcam photos chemin/vers/photos --square-mm 36.5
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
| Mise à l'échelle du téléphone (zoom numérique, mode portrait) | photos de tailles différentes, refusées | zoom ×1, mode photo standard |
