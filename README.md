# Station de fin de ligne · modules caméra

Une station qui calibre et teste des modules caméra en sortie de production, et les déclare conformes, rejetés ou à reprendre. Elle produit pour chacun des fichiers de calibration prêts à charger et un certificat traçable.

Elle tourne ici sur des modules simulés, avec des défauts injectés à l'aveugle, éventuellement par le lecteur lui-même. Le code de la station est celui qui tournerait sur le vrai banc. Il ne reçoit que des images, par une interface caméra, et ne lit jamais la vérité. Des tests le vérifient sur le code lui-même. La séparation est faite par le code, pas par deux processus isolés : c'est dit plus bas.

![Cellule de calibration : UR5e portant un module caméra devant une mire ChArUco (rendu Blender Cycles)](docs/media/cell-wide-960.jpg)

**Quatre pages, sans rien installer** : en ligne sur https://sciscito.github.io/camera-eol/, ou en ouvrant le fichier dans un navigateur.

| | |
|---|---|
| [`docs/index.html`](docs/index.html) | vue d'ensemble : contexte (navigation sans GNSS), cellule, validation, limites |
| [`docs/station.html`](docs/station.html) | un module passe en station : film du UR5e, images vues par le module, console, verdict, puis caméra-IMU |
| [`docs/cellule.html`](docs/cellule.html) | cellule robot : pilotes, mise en service du robot, axe optique de chaque module, magnétomètre, réglage de la mise au point, EEPROM, installation |
| [`docs/demarrer.html`](docs/demarrer.html) | mise en œuvre : nomenclature avec prix publics et sources, trois paliers, 14 essais avec commande et critère d'acceptation |

| Ce qui est démontré (en simulation) | Résultat |
|---|---|
| Lot de 50 modules, 13 défauts injectés à l'aveugle | 13/13 rejetés pour la bonne cause, 0 bon module rejeté |
| Logiciel de station sur images photoréalistes (Blender) | CONFORME, focale à 0,12 px de la vérité cachée |
| Rotation caméra-IMU, décalage d'horloge | 0,06° et 0,01 ms de la vérité |
| Mise en service du robot (cellule simulée fausse de 5,6 mm et 1,6° par rapport à sa CAO) | 0,07 mm et 0,007° après main-œil |
| Magnétomètre sur le même bras : fer dur, fer doux, montage, champ de la bride du robot | cap à 0,36° (95e centile) ; sans retirer la bride, 15,2° et rejeté |
| Netteté à la norme ISO 12233 (bord incliné), contre un flou connu | MTF50 à 3,6 % près au pire |
| Réglage de la mise au point : de combien tourner l'objectif | objectif vissé 24,0 µm trop loin retrouvé à 23,8 µm : « visser de 17° », conforme après réglage ; capteur basculé (0,89° pour 0,90°) et objectif mou rejetés sans réglage |
| Axe optique de chaque module, mesuré avec le robot | 0,704° mesuré pour 0,699° vrai |
| Budget d'erreur : ce qui compte sur un vrai banc | mire voilée de 1 mm : erreur ×11 ; plan « de face » : ×140 |
| Temps de cycle sur UR5e, ordre des vues optimisé | 87 s → 62 s par module |
| Tests | `python tests/run_tests.py` : 86 tests, environ 8 minutes |

![Tableau de bord d'un lot de 50 modules](docs/img/tableau.png)

## Sans rien installer

**Première lecture** : `docs/index.html`, la vue d'ensemble (contexte, cellule, validation, limites), puis `docs/station.html` : un module passe en station, film photoréaliste du bras UR5e, images vues par le module avec les coins lus, console, verdict, puis l'étape caméra-IMU. Détail dans [`blender/README.md`](blender/README.md).


Ouvrir **`docs/vitrine/index.html`** dans un navigateur, puis **« Visite guidée · 2 min »** en haut à droite : le tableau de bord d'un lot de 50 modules passé à l'aveugle, avec 13 modules à défaut injecté. Choisir un module rouge, puis **« Rejouer le passage en station »** : ses vraies images et ses vraies décisions défilent dans l'ordre où la station les a prises, du champ plat au verdict.

| Lot DEMO, 50 modules | Résultat |
|---|---|
| Défectueux rejetés pour la bonne cause | **13 / 13** |
| Défectueux laissés passer | 0 |
| Bons modules rejetés | 0 |
| Incidents de banc (reflets, robot pas immobile) | 136 ; 134 images refusées et reprises, 2 trop faibles pour fausser la mesure |
| Erreur sur la focale, contre la vérité | 0,15 px rms ; 100 % des erreurs dans les 2σ annoncés |
| Répétabilité, 25 passages du même module | Cg fx 4,5, fy 4,1, cx 15,7 (exigence 1,33). Simulateur : pas de dérive thermique ni de jeu mécanique, un vrai banc fera moins bien |
| Temps de cycle | 39 s par module, dont 3 s de calcul |
| Sabotage du code | 18 erreurs plantées une à une dans une copie du code : les 18 font échouer un test. Une première campagne en avait laissé passer une (station qui accepte toute image) : le test a été renforcé |

## En 20 minutes

```
pip install -r requirements.txt
python -m cameraeol
```

Cette commande affiche le parcours et ce qui est déjà fait :

| # | Étape | Commande | Ce que ça prouve |
|---|---|---|---|
| 1 | Ouvrir le poste | `python -m cameraeol demarrer` | Environnement, empreinte du code, limites, autotest de la détection, module étalon. Sans prise de poste de moins de 12 h, pour ce code et ces limites, la station refuse de tester. |
| 2 | Lire le code | `python -m cameraeol code` | Ordre de lecture, rôle de chaque fichier, frontière station / simulateur vérifiée. |
| 3 | Injecter ses propres défauts | `python -m cameraeol pieges` | Écrit `mes_pieges.toml` : quel module, quel défaut, quelle gravité. Ou `--hasard 10` pour ne pas les connaître soi-même. |
| 4 | Passer le lot à l'aveugle | `python -m cameraeol lot --blind mes_pieges.toml --out runs/AVEUGLE` | La vérité est scellée (sha256 dans `lot.json`) avant le premier verdict. |
| 5 | Lire les résultats | ouvrir `runs/AVEUGLE/index.html` | Chaque module, chaque image, chaque critère, puis « Révéler la vérité ». |
| 6 | Saboter le code | `python tools/sabotage.py --patch mes_sabotages.toml` | Ses propres erreurs, injectées une à une dans une copie du code : un test doit échouer pour chacune. Sans `--patch`, les 18 sabotages livrés. |
| 7 | Fausser le banc | `python -m cameraeol golden --stretch 1.003 1.0` | Une mire étirée de 0,3 % : l'étalon sort de ses limites, la ligne s'arrête. |
| 8 | Reprojection faible, focale fausse | `python tools/piege_rms.py` | Une calibration peut avoir une erreur de reprojection minuscule et une focale fausse. La station la refuse. |
| 9 | Une vraie caméra | `python -m cameraeol.phone` (téléphone) ou `python -m cameraeol.realcam webcam` | Le même code de détection et de calibration, sur une vraie caméra, avec la mire affichée à l'écran. Testé sur des images de synthèse, essai réel à faire. Guide : `docs/ESSAI-WEBCAM.md`. |

Tests : `python tests/run_tests.py` (ou `pytest`), 86 tests, environ 8 minutes ; `python tests/run_tests.py qc architecture` pour les rapides.

## Sur une vraie cellule robot

Pilotes écrits pour l'UR5e (RTDE), les caméras GenICam et UVC, l'éclairage et l'EEPROM I2C du module ; testés contre des simulateurs d'interface, pas encore sur matériel. Guide complet : [`docs/PRODUCTION.md`](docs/PRODUCTION.md).

```
python -m pip install -e .[cell]
python -m cameraeol cell check-plan        # les 21 vues en cibles robot, vérifiées avant tout mouvement
python -m cameraeol cell dry-run           # toute la pile de production contre une cellule simulée
python -m cameraeol budget                 # ce qui limite la précision d'un vrai banc, source par source
python -m cameraeol cell commission        # mise en service : caméra sur la bride, mire dans le repère robot
python -m cameraeol cell run               # production : calibration, verdict, EEPROM, axe optique
python -m cameraeol cell excite            # caméra-IMU : le robot joue l'excitation, le module s'enregistre
python -m cameraeol camimu <enregistrement> --calibration units/<série>/calibration.json
python -m cameraeol mag                    # magnétomètre : fer dur, fer doux, montage, champ de la bride
python -m cameraeol focus                  # netteté ISO 12233, réglage de la mise au point : de combien tourner l'objectif
```

La répétition à blanc part d'une cellule volontairement fausse par rapport à sa CAO : 1,5 mm et 1,6° sur la caméra, 5,6 mm et 1,3° sur la mire. La mise en service ramène ces écarts à 0,07 mm et 0,007°. Chaque module repart avec son axe optique mesuré à 0,007° près (0,704° mesuré pour 0,699° vrai). Tests : `python tests/run_tests.py cell camimu`.

## Ce que fait la station, pour un module

| Étape | Détail | Fichier |
|---|---|---|
| Identifier | numéro de série lu sur le module, résolution contrôlée | `station.py` |
| Champ plat | panneau diffus : taches, pixels chauds, vignettage, avant toute calibration | `imageqc.py` |
| Prises de vue | 21 poses planifiées (régions de l'image, inclinaisons, 4 vues de validation) ; chaque image passe des contrôles (coins lus, reflet, flou de bougé, netteté par rapport aux autres vues) ou est reprise | `poses.py`, `imageqc.py` |
| Netteté | largeur de bord mesurée sur la mire elle-même, modèle à deux bords (bord de case et bord du marqueur), vérifiée contre des flous connus | `imageqc.py` |
| Calibrer | Zhang + Levenberg-Marquardt (OpenCV), incertitude de chaque paramètre, vues aberrantes écartées, validation sur des vues que le solveur n'a jamais vues | `calibrate.py` |
| Juger | d'abord la validité de la mesure (couverture, incertitude, validation, niveau du champ plat), ensuite le produit (focale, centre optique, distorsion, netteté, taches) ; valeurs proches d'une limite signalées « marginales » | `qc.py` |
| Livrer | YAML OpenCV, camchain Kalibr, calibration écrite dans le module puis relue et comparée ; effacée si le module ne passe pas ; certificat avec l'empreinte des images, des coins mesurés et des limites | `artifacts.py`, `station.py` |

Trois verdicts, séparés exprès : **conforme**, **rejeté** (mesure fiable, produit hors tolérance), **à reprendre** (la mesure elle-même n'est pas fiable : on ne jette pas une pièce sur une mesure douteuse).

## Vérification indépendante

| Doute | Où regarder |
|---|---|
| La station triche-t-elle en lisant la vérité ? | `tests/test_architecture.py` ; `python -m cameraeol code` affiche la frontière |
| La vérité a-t-elle été modifiée après coup ? | sha256 de `_sealed/truth.json` écrit dans `lot.json` avant le premier module ; `verify` le recontrôle |
| Les tests détectent-ils les erreurs ? | `python tools/sabotage.py --patch` avec ses propres erreurs : la liste livrée est écrite par l'auteur des tests, une liste externe ne l'est pas |
| Les incertitudes annoncées sont-elles fiables ? | tableau « Précision contre la vérité » : part des erreurs réelles sous 2σ |
| Le moyen de mesure est-il capable ? | `python -m cameraeol repeat` : Cg et Cgk (étude type 1) |
| Le code qui a produit un certificat est-il celui du dépôt ? | version, commit et « .modifie » dans chaque certificat ; empreinte du code à la prise de poste |

## Limites connues

Relevées par une relecture critique indépendante. Celles qui faussaient un résultat sont corrigées ; celles-ci restent.

| Limite | Conséquence | Ce qu'il faudrait |
|---|---|---|
| Le simulateur utilise le même modèle de distorsion que la station (k3 = 0) | l'erreur de reprojection ne contient que le bruit des coins ; un vrai objectif grand angle laisse un résidu de modèle | vérité avec k3 ou modèle fisheye, contrôle du résidu en fonction du rayon |
| Défauts injectés surtout nets (gravité 1) | le score « défauts trouvés » est facile ; les cas limites se jouent à gravité 0,5-0,7 | balayage de gravité : probabilité de détection en fonction de la distance à la limite |
| Poussière simulée petite et contrastée ; vraie poussière sur la vitre : grande et pâle (1-5 %) | la détection de taches est trop facile ici | détection multi-échelle sur un champ plat moyenné |
| Reflet et bougé tirés au hasard à chaque prise | une reprise à la même pose efface le reflet, ce qui est optimiste pour un reflet réel | reflet fonction de la pose et de l'éclairage |
| Netteté du verdict station : une valeur médiane pour toute l'image | un capteur basculé n'est pas vu par ce critère | netteté par zone : faite dans l'étape de mise au point (`focus.py`), pas encore reprise dans le verdict de la station |
| Validation : chaque vue réservée garde sa propre pose ajustée | elle absorbe une partie d'une erreur de focale | comparer la pose mesurée à la pose commandée du robot |
| Couverture : une case comptée dès un coin | les extrémités de l'image restent peu mesurées (coins jusqu'à 75-80 % du rayon) | critère de rayon maximal couvert, plan de poses plus proche des bords |
| « Marginal » est un signal, pas une bande de garde | une valeur juste sous la limite passe | bande de garde réelle à partir de l'étude de répétabilité |
| Station et simulateur dans le même processus | la séparation est garantie par le code et ses tests, pas par le système | rejouer les images depuis des fichiers dans un processus séparé |

Et en général : les limites d'acceptation sont plausibles, pas issues d'un cahier des charges réel. Le calage caméra-IMU couvre rotation, décalage d'horloge et biais gyro ; la translation vient du plan mécanique.

**Passer sur un vrai banc** : `docs/DU-SIMULE-AU-REEL.md` dit ce qui est simulé, les problèmes réels et leurs parades, le plan de mise en service (installation, fonctionnement, performance, production, changement) et les cinq étapes pour brancher une vraie caméra.

## Organisation

```
cameraeol/        le code (python -m cameraeol code pour la carte)
config/products/  un fichier par produit : modèle nominal, mire, limites, étalon
tests/            tests, lançables sans pytest
tools/            sabotage.py, piege_rms.py, vitrine.py
docs/vitrine/     un lot complet, consultable sans installation
docs/             du simulé au réel
runs/             sorties (non versionnées)
```
