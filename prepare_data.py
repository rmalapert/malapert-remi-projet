"""
Étape 1 — Nettoyage minimal du jeu de données d'échecs (Lichess / Kaggle datasnaek/chess).

Entrée  : data/games.csv        (fichier brut téléchargé sur Kaggle)
Sortie  : data/games_clean.csv  (fichier propre utilisé par le serveur MCP)

Lancement : python prepare_data.py
"""
import os
import pandas as pd

# Chemins relatifs au fichier (et pas au dossier d'où l'on lance le script)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE_DIR, "data", "games.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "games_clean.csv")


def categorie_cadence(increment_code: str) -> str:
    """Transforme un code de cadence ("15+2") en catégorie (bullet, blitz, rapide, classique).

    "15+2" = 15 minutes de base + 2 secondes ajoutées à chaque coup.
    On classe uniquement sur le temps de base : la formule officielle de Lichess
    (base + 40 * incrément) rangeait 85 % des parties dans "rapide", ce qui rendait
    la comparaison entre cadences inutile (la plupart des parties ont une base de 10 min).
    """
    base_min = int(increment_code.split("+")[0])
    if base_min <= 2:
        return "bullet"      # 0 à 2 min
    if base_min <= 5:
        return "blitz"       # 3 à 5 min
    if base_min <= 15:
        return "rapide"      # 6 à 15 min
    return "classique"       # plus de 15 min


def main() -> None:
    df = pd.read_csv(RAW_PATH)
    print(f"Lignes brutes : {len(df)}")

    # 1. Doublons : le même `id` de partie apparaît plusieurs fois -> on garde la première occurrence.
    df = df.drop_duplicates(subset="id", keep="first")
    print(f"Après suppression des doublons d'id : {len(df)}")

    # 2. Données personnelles : on retire les pseudos des joueurs (white_id, black_id).
    df = df.drop(columns=["white_id", "black_id"])

    # 3. Dates : timestamps en millisecondes -> vraies dates (utile pour les courbes par année).
    df["date_partie"] = pd.to_datetime(df["created_at"], unit="ms")
    df["annee"] = df["date_partie"].dt.year
    df = df.drop(columns=["created_at", "last_move_at"])

    # 4. Cadence : 400 codes différents -> 4 catégories lisibles.
    df["cadence"] = df["increment_code"].apply(categorie_cadence)

    # 5. Ouvertures : 1477 noms très détaillés. On GARDE opening_name et on ajoute la famille :
    #    le texte avant le premier ":", "|" ou "#".
    #    Ex. "Queen's Pawn Game: Zukertort Variation" -> "Queen's Pawn Game" ; "Pirc Defense #5" -> "Pirc Defense".
    #    Limite : on suit le nommage du fichier, donc une même ouverture peut apparaître sous plusieurs familles
    #    (ex. le "London System" est parfois rangé sous "Queen's Pawn Game" ou "Indian Game").
    df["famille_ouverture"] = df["opening_name"].str.split(r"[:|#]", regex=True).str[0].str.strip()

    # 6. Colonnes calculées utiles aux questions : écart d'Elo (Blancs - Noirs) et Elo moyen.
    df["ecart_elo"] = df["white_rating"] - df["black_rating"]
    df["elo_moyen"] = ((df["white_rating"] + df["black_rating"]) / 2).round(0).astype(int)
    # Niveau des joueurs en 5 tranches (question 2). Le préfixe chiffré garde l'ordre au tri.
    df["tranche_elo"] = pd.cut(
        df["elo_moyen"], bins=[0, 1300, 1500, 1700, 1900, 4000],
        labels=["1. 1300 ou moins", "2. 1301-1500", "3. 1501-1700", "4. 1701-1900", "5. plus de 1900"],
    )

    # La liste des coups n'est pas utilisée dans les analyses : on la retire pour alléger le fichier.
    df = df.drop(columns=["moves"])

    df.to_csv(CLEAN_PATH, index=False)
    print(f"Fichier écrit : {CLEAN_PATH}  ({len(df)} lignes, {df.shape[1]} colonnes)")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
