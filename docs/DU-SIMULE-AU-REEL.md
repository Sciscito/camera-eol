# Du simulé au réel

Ce que la simulation remplace, ce qui casse sur une vraie ligne, et ce qu'il faut pour brancher la station sur du matériel.

## Ce qui est simulé, ce qui ne l'est pas

| Élément | Dans la démo | Sur la vraie ligne |
|---|---|---|
| Module caméra | `sim.SimCamera` : images rendues pixel par pixel (modèle sténopé + distorsion Brown-Conrady, flou optique, ombrage, bruit photonique et de lecture, 8 bits) | `hal.UvcCamera` ou le pilote du capteur (MIPI, GigE) |
| Robot ou platine | `sim.SimPositioner` : temps de trajet, jeu de 0,1° et 0,3 mm, parfois pas encore immobile à la prise | `hal.TaughtPosePositioner` (poses apprises) ou `hal.ManualPositioner` (opérateur guidé) |
| Éclairage | `sim.SimLighting` | panneau diffus pour le champ plat, éclairage croisé pour la mire |
| Mire | texture ChArUco rendue | mire imprimée certifiée ou verre chromé, `python -m cameraeol board` |
| Code de la station | **le même** : `station.py`, `calibrate.py`, `qc.py`, `imageqc.py`, `board.py` | identique, aucune ligne ne change |

La frontière est vérifiée par un test : aucun fichier de la station n'importe le simulateur.

## Problèmes réels et parades

| Problème | Ce qu'on observe | Parade dans la station | État |
|---|---|---|---|
| Robot pas immobile à la prise | coins étalés, calibration bruitée sans alerte | anisotropie des bords et comparaison à la netteté médiane du module : image refusée, reprise | démontré |
| Reflet de l'éclairage sur la mire | coins saturés | pixels saturés comptés dans l'enveloppe de la mire : image refusée, reprise | démontré |
| Mise au point ratée | géométrie conforme, image floue en vol | largeur de bord mesurée sur la mire elle-même, critère séparé de la géométrie | démontré |
| Poussière, pixels chauds | tache fixe, fausses détections | champ plat normalisé par son propre ombrage, avant toute calibration | démontré |
| Plan de poses trop pauvre | reprojection excellente, focale fausse | couverture, incertitudes, vues de validation jamais vues par le solveur : mesure refusée plutôt que fausse | démontré |
| Dérive du banc | tous les modules biaisés pareil | module étalon à la prise de poste et en tête de lot, ligne verrouillée | démontré (`golden --stretch`) |
| Mauvais fichier dans le mauvais drone | navigation faussée, introuvable ensuite | numéro de série lu sur le module, calibration écrite puis relue et comparée octet par octet, effacée si le module ne passe pas, certificat lié aux limites | démontré |
| Code modifié en production | résultats non reproductibles | empreinte du code et commit à la prise de poste, version « .modifie » dans chaque certificat | démontré |
| Dilatation thermique de l'objectif | focale et netteté qui bougent avec la température | calibration à température stabilisée, contrôle sur échantillon à deux températures | à faire |
| Obturateur déroulant | géométrie fausse en mouvement | capteur global shutter, ou prises uniquement à l'arrêt (déjà imposé) | couvert par la séquence |
| Calage caméra-IMU | navigation sans GPS qui dérive | mouvement d'excitation devant la mire, outil Kalibr (format déjà produit) | étape suivante |
| Mire abîmée ou sale | coins manquants ou décalés | empreinte de la mire dans chaque certificat ; contrôle visuel et remplacement planifié | partiel |

## Mise en service : qualifier le banc avant de lui faire confiance

Une station de test est elle-même un moyen de mesure. Elle se qualifie en trois temps avant de juger des pièces, puis se surveille en production. Les critères ci-dessous sont ceux que ce code sait déjà vérifier ; les chiffres propres au produit (tolérances, nombre de pièces maîtresses) viennent du cahier des charges, pas de cette démo.

| Phase | Ce qu'on vérifie | Critère d'acceptation | Outil |
|---|---|---|---|
| Installation | Le matériel est celui prévu : caméra lue par son pilote, mire mesurée (pas des cases, planéité), panneau lumineux homogène, poses du robot répétables | Mire : empreinte enregistrée, dimensions relevées sur l'objet réel. Panneau : niveau dans la fenêtre du champ plat | `python -m cameraeol board`, fichier produit |
| Fonctionnement | La chaîne de mesure fait ce qu'on croit | Prise de poste complète sans `--dev` : autotest de détection sous 0,10 px, étalon dans ses limites. Sabotage : chaque erreur plantée fait tomber un test | `demarrer`, `tools/sabotage.py` |
| Performance | Le banc est capable, et il trie juste | Étude type 1 sur l'étalon : au moins 25 passages, Cg et Cgk ≥ 1,33. Lot pilote avec des pièces maîtresses (défauts connus, dont des cas limites) : tous rejetés pour la bonne cause, aucun bon module rejeté | `repeat`, `lot --blind` |
| Production | Rien n'a bougé depuis | Prise de poste de moins de 12 h pour ce code et ces limites ; étalon en tête de lot ; carte de contrôle sans point inhabituel | `demarrer`, tableau de bord |
| Changement | Une modification ne passe pas en douce | Toute modification du code ou des limites change son empreinte : la station refuse de tester jusqu'à une nouvelle prise de poste. Après modification : tests, sabotage, lot pilote | empreinte, `lot --blind` |

Si opérateurs et postes sont plusieurs, ajouter une étude répétabilité et reproductibilité (type 2) : plusieurs opérateurs, plusieurs pièces, plusieurs passages.

## Pour brancher du vrai matériel

1. Écrire un pilote qui respecte `hal.CameraDevice` : `serial_number`, `resolution`, `capture`, `write_calibration`, `read_calibration`. Environ 50 lignes pour une caméra USB, c'est `hal.UvcCamera`.
2. Apprendre les poses au robot une fois (`hal.TaughtPosePositioner`), ou guider l'opérateur (`hal.ManualPositioner`).
3. Créer le fichier produit dans `config/products/` : modèle nominal, mire, limites, valeurs de l'étalon.
4. Faire l'étude de capabilité sur le vrai banc (`python -m cameraeol repeat`, Cg et Cgk ≥ 1,33) avant de juger une seule pièce.
5. Recaler les limites sur un premier lot réel : les limites de la démo sont plausibles, pas issues d'un cahier des charges.

Pour essayer tout de suite sans banc : `python -m cameraeol.realcam` calibre une webcam avec la mire affichée sur l'écran, avec le même code de détection et de calibration.
