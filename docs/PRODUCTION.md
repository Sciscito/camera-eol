# Mettre la station sur une vraie ligne

Ce document dit ce qu'il faut acheter (prix et sources : `docs/demarrer.html`), installer, mesurer et vérifier pour faire tourner la station sur une vraie cellule robot, avec un vrai module caméra. Tout le code cité existe et est testé contre des faux matériels. Il n'a pas encore tourné sur un vrai UR5e : c'est la première chose à faire, et la répétition à blanc (`cell dry-run`) dit ce qu'on doit s'attendre à voir.

## 1. La cellule

| Élément | Ce qui compte | Dans le code |
|---|---|---|
| Robot | UR5e (ou tout UR e-Series), mode commande à distance, RTDE actif. TCP réglé sur la bride : le décalage caméra vit dans le fichier de mise en service, pas sur le pupitre, pour qu'une modification au pupitre ne déplace pas la caméra en silence | `drivers/ur_rtde.py` |
| Nid sur la bride | Tient le module par ses appuis de montage, pas par son boîtier optique : c'est ce qui rend la mesure d'axe optique (boresight) utile à l'intégration | `handeye.boresight` |
| Mire | ChArUco 11 × 8 carrés de 30 mm, imprimée sur un support rigide et plan (verre ou panneau composite aluminium). La planéité compte plus que la résolution d'impression : une mire voilée passe pour de la distorsion | `config/products/*.toml`, `[target]` |
| Pied de mire | Fixé au banc. S'il bouge, la mise en service est à refaire : la station refuse de tourner si le fichier cellule est plus récent que la mise en service | `cellrun.measured_geometry` |
| Éclairage mire | Diffus. Le rendu photoréaliste a montré qu'un panneau LED en face de la mire inclinée crée un reflet qui fait refuser 3 vues sur 21 : panneau incliné, diffuseur, ou polariseurs croisés | `drivers/lighting.py` |
| Champ plat | Panneau lumineux uniforme amené devant l'objectif (taches, pixels chauds, vignetage) | mode `flat_field` |
| Interface caméra | Selon le module : USB3 Vision ou GigE Vision (GenTL), UVC, ou le calculateur compagnon qui relaie un capteur MIPI | `drivers/genicam.py`, `hal.UvcCamera` |
| Mémoire du module | EEPROM I2C (classe 24C64) lue par le calculateur compagnon ou un adaptateur USB-I2C | `eeprom.py` |

## 2. Installer

```
python -m pip install -e .[cell]        # numpy, opencv, scipy + ur_rtde, harvesters, pyserial, smbus2
```

Puis installer le producteur GenTL du fabricant de la caméra (le fichier `.cti`) et remplir `config/cells/ur5e-eol.toml` : adresse du robot, chemin du `.cti`, port du contrôleur d'éclairage et ses commandes, bus I2C. Les lignes à modifier sont marquées `EDIT`.

## 3. Mettre en service, dans cet ordre

1. **Vérifier le plan sur la CAO**, sans matériel : `python -m cameraeol cell check-plan`. Pour chacune des 21 vues : atteinte, distance au banc (aussi pendant le trajet : `moveJ` interpole en articulaire, un départ et une arrivée sûrs ne font pas un trajet sûr), marge aux singularités. Une vue refusée bloque tout.
2. **Calibrer un module de référence** une fois (le même code, `python -m cameraeol live` ou la station), et garder son `calibration.json` dans `commissioning/`.
3. **Mise en service** : `python -m cameraeol cell commission`. Le robot montre la mire au module de référence sous 17 vues, tournées autour des trois axes. Le calcul (forme fermée OpenCV, puis moindres carrés sur les pixels) donne la caméra dans la bride et la mire dans le repère robot, avec leurs incertitudes et le résidu de chaque vue. Une vue isolée avec un gros résidu désigne une pose robot à vérifier.
4. **Revérifier le plan** avec la géométrie mesurée : `cell check-plan --out runs/cell`.
5. **Étude de capabilité** du moyen de mesure (`python -m cameraeol repeat`, Cg et Cgk ≥ 1,33) avant de juger une seule pièce.
6. **Production** : `python -m cameraeol cell run`. L'opérateur pose le module, la station fait ses 21 vues, calcule, juge, écrit la calibration dans l'EEPROM du module, la relit, puis mesure l'axe optique du module avec le robot.

Ce que la répétition à blanc (`python -m cameraeol cell dry-run`) donne avec une cellule simulée volontairement différente de sa CAO :

| | CAO | Après mise en service |
|---|---|---|
| Caméra sur la bride | 1,49 mm, 1,58° d'erreur | 0,074 mm, 0,007° |
| Mire dans le repère robot | 5,59 mm, 1,29° | 0,015 mm, 0,003° |
| Module de production | CONFORME | CONFORME |
| Axe optique du module (vrai : 0,699°) | 1,89° mesuré, résidu 4,16 px | 0,704° mesuré, résidu 0,089 px |

Deux lectures. Les intrinsèques ne dépendent pas de la mise en service : un module est bien calibré même sur la CAO. L'axe optique, si : sans mise en service il est faux de 2,0°, mais le résidu de 4,2 px le signale de lui-même.

L'incertitude annoncée par le calcul main-œil (0,013 mm) est plus petite que l'erreur réelle (0,074 mm) : elle ne voit que le bruit des pixels, pas la répétabilité du robot (0,03 mm simulés ici). Sur la vraie cellule, refaire la mise en service deux fois et comparer donne la vraie dispersion.

## 4. Ce qui limite la précision

`python -m cameraeol budget` (une minute environ) applique chaque source d'erreur d'un vrai banc seule, sur une référence propre (coins à 0,08 px, mire plane, impression exacte, plan de 21 vues), puis recalibre avec le solveur de la station ; 16 essais par réglage. Mesure : l'écart de direction du rayon derrière chaque pixel, 95e centile sur l'image, rotation commune retirée (la calibration caméra-IMU l'absorbe).

Référence : 1,30′, soit 3,8 cm d'écart latéral à 100 m.

| Source | Valeur | Erreur de rayon | Contre la référence |
|---|---|---|---|
| Bruit de détection des coins | 0,04 px | 0,65′ | ×0,5 |
| Bruit de détection des coins | 0,08 px | 1,30′ | ×1,0 |
| Bruit de détection des coins | 0,15 px | 2,43′ | ×1,9 |
| Bruit de détection des coins | 0,30 px | 4,86′ | ×3,8 |
| Planéité de la mire (flèche au centre) | 0,05 mm | 1,13′ | ×0,9 |
| Planéité de la mire (flèche au centre) | 0,30 mm | 3,96′ | ×3,1 |
| Planéité de la mire (flèche au centre) | 1,00 mm | 13,73′ | ×10,6 |
| Échelle d'impression x / y différente | 0,05 % | 1,57′ | ×1,2 |
| Échelle d'impression x / y différente | 0,20 % | 3,35′ | ×2,6 |
| Nombre de vues de calibration | 8 vues | 1,08′ | ×0,8 |
| Nombre de vues de calibration | 12 vues | 1,44′ | ×1,1 |
| Nombre de vues de calibration | 17 vues | 1,30′ | ×1,0 |
| Plan de prises | de face | 181,35′ | ×139,9 |

Ce que ça impose au vrai banc : une mire plane au dixième de millimètre (verre ou panneau usiné, pas de papier collé), une échelle vérifiée en x et en y, des images nettes, et jamais de plan « de face ». Le nombre de vues compte surtout pour les mauvais cas : la médiane bouge peu, le 90e centile se dégrade avec moins de vues.

## 5. Temps de cycle

L'ordre des vues ne change rien à la calibration (toutes les vues sont résolues ensemble) mais tout au robot. `cell.optimize_order` choisit l'ordre, la solution articulaire de chaque vue, et quand c'est plus court la même vue avec la mire tournée de 180° dans son plan (mêmes points dans l'image, identifiants permutés). `cell check-plan` et `cell run` l'utilisent.

| | Ordre du plan | Ordre optimisé |
|---|---|---|
| Mouvements du robot | 68 s | 44 s |
| Cycle complet par module | 87 s (41/h) | 62 s (57/h) |

Mouvements calculés avec le profil moveJ (0,8 rad/s, 1,2 rad/s²) sur la cellule mesurée de la répétition à blanc. Stabilisation (0,25 s par vue), prise de vue, champ plat, calcul et chargement (6 s) sont des hypothèses écrites dans `cell.cycle_estimate`, à remplacer par les mesures de la vraie cellule. Pour aller plus vite : monter la vitesse moveJ dans la limite de la sécurité de la cellule, ou deux nids pour charger un module pendant que le robot travaille sur l'autre.

## 6. Ce que chaque module emporte

- `calibration.json` : JSON canonique (empreinte sha256 reproductible), aussi écrit dans l'EEPROM du module ;
- `camera_opencv.yaml` et `camchain_kalibr.yaml` : chargés tels quels par OpenCV et par Kalibr, OpenVINS, VINS-Fusion ;
- `certificate.json` : verdict, chaque critère, version du logiciel, empreinte des limites ;
- `boresight.json` : rotation de l'axe optique par rapport aux appuis de montage, avec son incertitude.

Image EEPROM (petit-boutiste) : `CEOL`, version de format, drapeaux, longueur, CRC-32, 16 premiers octets du sha256 de la calibration, puis la calibration compressée (environ 340 octets sur 8 192). Écriture page par page, relecture complète, comparaison octet par octet. À la lecture, une seule vérification ratée et le module est traité comme non calibré.

## 7. Caméra-IMU

1. `python -m cameraeol cell excite` choisit la vue de départ (la première dont l'excitation passe tous les contrôles), vérifie la trajectoire de 10 s (vitesse articulaire sous 80 % de la limite du UR5e, poignet loin de sa singularité, distance au banc), puis la joue en `servoJ` à 500 Hz. Depuis la vue `region-01`, l'excitation demanderait 3,5 rad/s sur la CAO et 2,8 rad/s sur la cellule mesurée de la répétition à blanc, au-dessus du plafond de 2,5 : refusée.
2. Le module s'enregistre lui-même, caméra et IMU sur la même horloge, au format EuRoC / ASL.
3. `python -m cameraeol camimu <dossier> --calibration units/<série>/calibration.json` : rotation caméra-IMU, décalage d'horloge et biais gyro, leurs incertitudes, le jugement, et le bloc `T_cam_imu` / `timeshift_cam_imu` au format Kalibr.

Testé sur 200 images rendues écrites puis relues dans ce format : rotation à moins de 0,08°, horloge à moins de 0,5 ms. Le bras de levier caméra-IMU n'est pas estimé (il faut des accélérations bien excitées et un modèle d'accéléromètre) : à prendre sur le plan du module ou dans Kalibr.

## 7 bis. Magnétomètre

`python -m cameraeol mag` (une seconde) : la démonstration complète, avec ses hypothèses écrites (`cameraeol/magcal.py`).

| Étape | Ce qui se passe |
|---|---|
| Mise en service | Un module de référence, dont le fer dur est connu (calibré hors du robot, sur un plateau tournant amagnétique), passe la séquence. L'écart donne le champ de la bride : tout ce qui est fixé à la bride et tourne avec le module (nid, vis, inserts, pièces aimantées du poignet qui suivent la bride). |
| Lectures | Pendant les 21 vues, puis une séquence de poignet à la vue centrale : le module bascule de 80° vers le haut à 80° vers le bas par pas de 20°, et fait un tour complet du dernier axe à chaque pas. La caméra n'a pas besoin de voir la mire. |
| Calcul | Ellipsoïde (fer dur, fer doux) par moindres carrés avec incertitudes, puis rotation du capteur par rapport au module, à partir des orientations données par le robot. Le champ de la bride est retiré. |
| Jugement | Validité : couverture de la sphère, incertitude du fer dur, résidu. Produit : fer dur du module, fer doux, montage, erreur de cap. |

Résultats de la démonstration :

| Cas | Erreur de cap (95e centile, module hors du robot) | Verdict |
|---|---|---|
| Sans calibration | 33,0° | |
| Calibré sur le robot, bride non retirée | 15,2° | REJETÉ |
| 21 vues seules, sans séquence de poignet (couverture 0,013) | 168,3° | À REPRENDRE |
| Calibré, bride retirée | 0,36° | CONFORME |

Fer dur du module retrouvé à 0,051 µT, montage à 0,044°. Champ de la bride : 10,0 µT, retrouvé à la mise en service. Un module avec une vis aimantée près du capteur est rejeté pour son seul fer dur.

À mesurer sur la vraie cellule, au lieu des hypothèses : le champ local (norme et inclinaison, avec une sonde de référence), le bruit du capteur, le champ de la bride. Le champ des moteurs de la base et du coude change avec la configuration du bras et n'est pas modélisé : garder le module loin d'eux, ou prévoir une rallonge amagnétique entre la bride et le nid. La séquence de poignet doit encore passer par `cell check-plan`.

## 7 ter. Netteté et réglage de la mise au point

Pour les modules dont l'objectif n'est pas encore collé (ou tenu par un contre-écrou), la station dit de combien le tourner. `python -m cameraeol focus` rejoue la preuve.

| Étape | Ce qui se passe |
|---|---|
| Mire | Carrés sombres inclinés de 5° (méthode du bord incliné, ISO 12233), placés devant le centre et les quatre coins de l'image |
| Balayage | Le robot place le module à 7 distances, de 90 à 260 mm |
| Mesure | MTF50 de chaque zone par e-SFR : position du bord ligne à ligne, fonction de bord suréchantillonnée ×4, dérivée, fenêtre, transformée de Fourier. Quatre bords par zone, médiane |
| Diagnostic | Lentille mince : le flou est linéaire en 1/(d − f). La loi de flou de l'objectif (ouverture, taille du pixel) donne pour chaque zone la distance de meilleure netteté, donc la position de l'objectif. Un pas en désaccord avec les autres est écarté, jamais plus d'un |
| Décision | Centre : erreur de mise au point, convertie en degrés de rotation sur le filetage M12 × 0,5. Coins : basculement du plan image, que la bague ne corrige pas. Meilleur point : qualité de la lentille elle-même |

| Cas | Retrouvé (vrai) | Verdict |
|---|---|---|
| Bon module | 2,7 µm (2,0) | CONFORME, rien à régler |
| Objectif vissé trop loin | 23,8 µm (24,0) | À RÉGLER : visser de 17°, puis CONFORME après réglage |
| Capteur basculé | 0,89° (0,90) | REJETÉ : basculement, non réglable par la bague |
| Objectif mou | | REJETÉ : même au meilleur point, sous la limite |

Contrôle de la mesure elle-même : bords inclinés avec un flou gaussien connu, intégrés sur le pixel, bruités. MTF50 à 3,6 % près au pire.

Hypothèses : lentille mince à plan image plat hors basculement (un vrai grand angle ajoute courbure de champ et astigmatisme, à mesurer une fois sur le module de référence et à retrancher), ouverture f/2 et pas de filetage lus sur les fiches techniques, mise au point voulue à 20 m. Les limites (MTF50 ≥ 0,25 au centre, ≥ 0,20 dans les coins, tolérance de 5 µm) sont plausibles, pas tirées d'un cahier des charges. À corréler une fois avec un outil du marché sur les mêmes modules (essai E13 de `docs/demarrer.html`).

## 8. Adapter à un autre module

- **Produit** : un fichier `config/products/<id>.toml` (modèle nominal, mire, limites). La mire doit couvrir 30 à 60 % du champ aux distances du plan ; la station vérifie la couverture de l'image de toute façon.
- **Stockage** : si la calibration ne va pas dans une EEPROM I2C, écrire un objet avec `write(blob)` et `read()` (une vingtaine de lignes) et le passer au pilote caméra.
- **Optique très grand angle** : le modèle actuel est sténopé + distorsion radiale et tangentielle (OpenCV `k1 k2 p1 p2`, Kalibr `pinhole-radtan`). Au-delà d'environ 120° de champ horizontal, il faut le modèle fisheye équidistant (Kannala-Brandt, OpenCV `cv2.fisheye`, Kalibr `pinhole-equi`) : pas encore fait.
- **Limites** : celles du fichier produit sont plausibles, pas tirées d'un cahier des charges. Les recaler sur un premier lot réel et sur ce que le filtre de navigation tolère.

## 9. Ce qui n'est pas encore traité

- Aucun essai sur un vrai UR5e ni sur une vraie caméra industrielle : les pilotes suivent la documentation des bibliothèques et sont testés contre des faux qui en imitent l'interface.
- Précision absolue du robot : le calcul suppose que la cinématique du contrôleur est exacte. Les UR e-Series sont livrés avec une calibration cinématique propre à chaque robot ; le résidu par vue de la mise en service montre ce qu'il en reste.
- Température : la focale d'un objectif M12 bouge avec la température. La station calibre à la température de l'atelier ; une vérification à chaud et à froid se ferait en étuve, sur échantillon.
- Bras de levier caméra-IMU et calibration de l'accéléromètre (voir § 5).
