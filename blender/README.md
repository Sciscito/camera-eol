# Banc photoréaliste : la cellule dans Blender, le vrai logiciel de station sur les images

Ce dossier ajoute trois choses au projet, sans modifier le code de la station :

1. **La cellule** : un UR5e (modèle officiel MuJoCo Menagerie, maillages et couleurs) porte le module caméra dans un nid imprimé, devant la mire ChArUco de la station. Rendu Blender Cycles, éclairage HDRI d'atelier (Poly Haven, CC0).
2. **Le bras suit le vrai plan de capture** : `cell_plan.py` résout la cinématique inverse du UR5e (géométrie Menagerie, corps par corps) pour les 21 poses que `cameraeol.poses.calibration_plan` demande, vérifie qu'aucun segment du bras ne descend sous le plan de travail, puis ajoute l'excitation caméra-IMU (trajectoire partagée avec `cameraeol.camimu`). Vitesse articulaire max 2,6 rad/s (limite UR5e : 3,14).
3. **Le module voit la scène** : Blender rend, pour chaque pose, ce que verrait un sténopé idéal à la position exacte du module (canevas grand angle, suréchantillonné 2×, radiométrie linéaire). `photoreal_station.py` applique ensuite l'objectif et le capteur de *ce* module (distorsion, centre optique, flou, vignetage, bruit photonique et de lecture, 8 bits), tirés au hasard et cachés, puis branche ces images sur la station par les interfaces matérielles (`CameraDevice`, `Positioner`, `Lighting`). La station calibre et juge sans rien savoir.

## Résultat (module PR-0001)

| | vérité | mesuré | écart |
|---|---|---|---|
| fx (px) | 640,00 | 639,88 | −0,12 (σ annoncé 0,41) |
| fy (px) | 640,12 | 639,86 | −0,26 |
| cx (px) | 639,12 | 639,19 | +0,07 |
| cy (px) | 397,15 | 397,42 | +0,27 |
| k1 | −0,28318 | −0,28315 | +0,00004 |
| k2 | 0,06504 | 0,06503 | −0,00001 |

Verdict CONFORME, reprojection 0,150 px, validation 0,151 px, netteté 2,12 px (limite 2,80). **3 vues sur 21 refusées** : sur ces vues inclinées vers le haut, le panneau LED du plafond se reflète sur la mire et la blanchit. La station les a reprises puis abandonnées, chacune pour la raison qu'elle mesure (trop peu de coins, image plus floue que les autres, flou directionnel lu dans le dégradé du reflet), et a passé avec 14 vues au solveur pour 14 exigées, donc à la limite. Sur une vraie cellule : diffuseur, panneau incliné, ou poses revues. Le moteur de rendu interne de la station ne modélisait pas ce reflet ; Blender l'a fait apparaître.

Un premier rendu avec le filtre de pixel par défaut de Cycles (1,5 px) donnait des images trop douces : netteté 2,76 px pour 2,80 et focale à +0,68 px. Le filtre est réduit à 0,7 px, le flou optique étant appliqué ensuite par le modèle du capteur.

**Caméra-IMU, même module** (`python blender/camimu_demo.py`) : 300 images pendant l'excitation, toutes exploitées. Rotation caméra→IMU retrouvée à 0,058° de la vérité (σ annoncé 0,083°), décalage d'horloge 7,31 ms pour 7,30 vrai (σ 0,15 ms), biais gyro à 0,004 °/s près. Verdict CONFORME.

## Limites

- Le champ plat reste le modèle analytique (pas de panneau lumineux dans la scène).
- Pas de vibration du bras : les vues sont rendues aux poses exactes atteintes par la cinématique (erreur < 0,05 mm).
- Un seul module photoréaliste ; le lot de 50 passe par le moteur interne, plus rapide.

## Refaire

```
# 1. actifs (non versionnés)
#    UR5e : https://github.com/google-deepmind/mujoco_menagerie/tree/eea4c7431b63da8278b0ff31638e0b0e941cec0e/universal_robots_ur5e  -> assets/ur5e/ (*.obj, ur5e.xml, LICENSE)
#    HDRI : https://polyhaven.com/a/aerodynamics_workshop (4k .hdr) -> assets/hdri/
python blender/cell_plan.py                                   # cinématique, 82 s de mouvement -> out/plan.json
blender -b -P blender/build_scene.py -- still                 # 3 plans fixes (RTX 3070 : ~25 s chacun)
blender -b -P blender/build_scene.py -- camviews 64           # 21 vues du module (~50 s chacune)
python blender/photoreal_station.py                           # la vraie station sur ces images
python blender/camimu_demo.py                                 # étape caméra-IMU sur le même module
blender -b -P blender/build_scene.py -- anim 2 40             # film (1 image sur 2, ~50 min)
blender -b -P blender/encode_film.py                          # -> out/cell.mp4
python blender/export_web.py                                  # -> docs/media/ pour docs/index.html et docs/station.html
```
