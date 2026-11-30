# Source des données

| | |
|---|---|
| **Jeu de données** | Chess Game Dataset (Lichess) |
| **URL** | https://www.kaggle.com/datasets/datasnaek/chess |
| **Origine** | API publique de Lichess : parties de joueurs de certaines équipes, 2013-2017 |
| **Date de récupération** | 24/11/2026 |
| **Licence** | CC0 : Public Domain (https://creativecommons.org/publicdomain/zero/1.0/) |
| **Fichier brut** | `data/games.csv` : 20 058 lignes, 16 colonnes |
| **Fichier nettoyé** | `data/games_clean.csv` : 19 113 lignes, 18 colonnes (généré par `prepare_data.py`) |

## Colonnes du fichier nettoyé

| Colonne | Description |
|---|---|
| `id` | identifiant de la partie (unique après nettoyage) |
| `rated` | partie classée (`True`) ou non |
| `turns` | nombre de coups de la partie |
| `victory_status` | fin de partie : `mate`, `resign`, `outoftime`, `draw` |
| `winner` | `white`, `black` ou `draw` |
| `increment_code` | cadence brute (`15+2` = 15 min + 2 s par coup) |
| `cadence` | catégorie calculée sur le temps de base : `bullet` (≤ 2 min), `blitz` (3-5), `rapide` (6-15), `classique` (> 15) |
| `white_rating`, `black_rating` | Elo des Blancs et des Noirs |
| `ecart_elo` | `white_rating - black_rating` (calculée) |
| `elo_moyen` | moyenne des deux Elo (calculée) |
| `opening_eco` | code ECO de l'ouverture |
| `opening_name` | nom détaillé de l'ouverture |
| `famille_ouverture` | texte de `opening_name` avant le premier `:`, `\|` ou `#` (calculée) |
| `tranche_elo` | niveau des joueurs d'après `elo_moyen` : 1300 ou moins, 1301-1500, 1501-1700, 1701-1900, plus de 1900 (calculée) |
| `opening_ply` | nombre de demi-coups de la phase d'ouverture |
| `date_partie`, `annee` | date et heure de la partie (converties depuis un timestamp) et année. Environ 46 % des timestamps du fichier Kaggle sont arrondis : l'heure n'est pas fiable |

## Transformations par rapport au fichier brut

Doublons d'`id` supprimés (-945 lignes) ; pseudos des joueurs (`white_id`, `black_id`) supprimés ; timestamps convertis en dates ;
colonnes `cadence`, `famille_ouverture`, `ecart_elo`, `elo_moyen`, `tranche_elo`, `annee` ajoutées ; liste des coups (`moves`) retirée.
