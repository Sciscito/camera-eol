# Mettre la station sur une vraie ligne

Ce document dit ce qu'il faut acheter, installer, mesurer et vérifier pour faire tourner la station sur une vraie cellule robot, avec un vrai module caméra. Tout le code cité existe et est testé contre des faux matériels. Il n'a pas encore tourné sur un vrai UR5e : c'est la première chose à faire, et la répétition à blanc (`cell dry-run`) dit ce qu'on doit s'attendre à voir.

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
| Caméra sur la bride | 1,49 mm, 1,58° d'erreur | 0,064 mm, 0,006° |
| Mire dans le repère robot | 5,59 mm, 1,29° | 0,021 mm, 0,005° |
| Module de production | CONFORME | CONFORME |
| Axe optique du module (vrai : 0,699°) | 1,73° mesuré, résidu 2,87 px | 0,705° mesuré, résidu 0,089 px |

Deux lectures. Les intrinsèques ne dépendent pas de la mise en service : un module est bien calibré même sur la CAO. L'axe optique, si : sans mise en service il est faux de 1,8°, mais le résidu de 2,9 px le signale de lui-même.

L'incertitude annoncée par le calcul main-œil (0,014 mm) est plus petite que l'erreur réelle (0,064 mm) : elle ne voit que le bruit des pixels, pas la répétabilité du robot (0,03 mm simulés ici). Sur la vraie cellule, refaire la mise en service deux fois et comparer donne la vraie dispersion.

## 4. Ce que chaque module emporte

- `calibration.json` : JSON canonique (empreinte sha256 reproductible), aussi écrit dans l'EEPROM du module ;
- `camera_opencv.yaml` et `camchain_kalibr.yaml` : chargés tels quels par OpenCV et par Kalibr, OpenVINS, VINS-Fusion ;
- `certificate.json` : verdict, chaque critère, version du logiciel, empreinte des limites ;
- `boresight.json` : rotation de l'axe optique par rapport aux appuis de montage, avec son incertitude.

Image EEPROM (petit-boutiste) : `CEOL`, version de format, drapeaux, longueur, CRC-32, 16 premiers octets du sha256 de la calibration, puis la calibration compressée (environ 340 octets sur 8 192). Écriture page par page, relecture complète, comparaison octet par octet. À la lecture, une seule vérification ratée et le module est traité comme non calibré.

## 5. Caméra-IMU

1. `python -m cameraeol cell excite` choisit la vue de départ (la première dont l'excitation passe tous les contrôles), vérifie la trajectoire de 10 s (vitesse articulaire sous 80 % de la limite du UR5e, poignet loin de sa singularité, distance au banc), puis la joue en `servoJ` à 500 Hz. Depuis la vue `region-01`, l'excitation demanderait 3,5 rad/s sur la CAO et 2,8 rad/s sur la cellule mesurée de la répétition à blanc, au-dessus du plafond de 2,5 : refusée.
2. Le module s'enregistre lui-même, caméra et IMU sur la même horloge, au format EuRoC / ASL.
3. `python -m cameraeol camimu <dossier> --calibration units/<série>/calibration.json` : rotation caméra-IMU, décalage d'horloge et biais gyro, leurs incertitudes, le jugement, et le bloc `T_cam_imu` / `timeshift_cam_imu` au format Kalibr.

Testé sur 200 images rendues écrites puis relues dans ce format : rotation à moins de 0,08°, horloge à moins de 0,5 ms. Le bras de levier caméra-IMU n'est pas estimé (il faut des accélérations bien excitées et un modèle d'accéléromètre) : à prendre sur le plan du module ou dans Kalibr.

## 6. Adapter à un autre module

- **Produit** : un fichier `config/products/<id>.toml` (modèle nominal, mire, limites). La mire doit couvrir 30 à 60 % du champ aux distances du plan ; la station vérifie la couverture de l'image de toute façon.
- **Stockage** : si la calibration ne va pas dans une EEPROM I2C, écrire un objet avec `write(blob)` et `read()` (une vingtaine de lignes) et le passer au pilote caméra.
- **Optique très grand angle** : le modèle actuel est sténopé + distorsion radiale et tangentielle (OpenCV `k1 k2 p1 p2`, Kalibr `pinhole-radtan`). Au-delà d'environ 120° de champ horizontal, il faut le modèle fisheye équidistant (Kannala-Brandt, OpenCV `cv2.fisheye`, Kalibr `pinhole-equi`) : pas encore fait.
- **Limites** : celles du fichier produit sont plausibles, pas tirées d'un cahier des charges. Les recaler sur un premier lot réel et sur ce que le filtre de navigation tolère.

## 7. Ce qui n'est pas encore traité

- Aucun essai sur un vrai UR5e ni sur une vraie caméra industrielle : les pilotes suivent la documentation des bibliothèques et sont testés contre des faux qui en imitent l'interface.
- Précision absolue du robot : le calcul suppose que la cinématique du contrôleur est exacte. Les UR e-Series sont livrés avec une calibration cinématique propre à chaque robot ; le résidu par vue de la mise en service montre ce qu'il en reste.
- Température : la focale d'un objectif M12 bouge avec la température. La station calibre à la température de l'atelier ; une vérification à chaud et à froid se ferait en étuve, sur échantillon.
- Bras de levier caméra-IMU et calibration de l'accéléromètre (voir § 5).
