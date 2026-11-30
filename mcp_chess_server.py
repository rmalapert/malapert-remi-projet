"""
Étape 2 — Serveur MCP « parties d'échecs » (FastMCP).

Rappel du cours (séance 10) :
- MCP = Model Context Protocol. Un SERVEUR expose des outils ; un CLIENT (notre agent) les découvre
  et les appelle. Ici, client et serveur communiquent par le transport « stdio » : le client lance ce
  script comme sous-processus et échange des messages JSON avec lui sur son entrée/sortie standard.
- Chaque outil est décoré par @mcp.tool(). Sa DOCSTRING est lue par le LLM pour choisir le bon outil :
  elle doit donc être claire et précise.
- Chaque outil retourne une `str` (jamais un DataFrame) : le LLM ne manipule que du texte.

Trois outils, un par question métier :
    1. stats_ouvertures  : ouvertures les plus jouées et résultats (Blancs / Noirs / nulles)
    2. stats_par_elo     : durée et fin des parties selon le niveau des joueurs
    3. stats_par_cadence : durée et fin des parties selon la cadence

Les données viennent de data/games_clean.csv (produit par prepare_data.py).
Les requêtes DuckDB utilisent des paramètres liés (`?`) pour toute valeur venant du LLM : jamais de
f-string construite à partir de son entrée, pour éviter les injections SQL.
"""
import os

import duckdb
from mcp.server.fastmcp import FastMCP

# Le serveur porte un nom descriptif (visible côté client)
mcp = FastMCP("ChessServer")

# Chemin relatif au fichier, pas au dossier de lancement
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "games_clean.csv")

# Nombre minimal de parties pour classer une ouverture selon un taux (sinon le taux n'est pas fiable)
MIN_PARTIES = 100

# Morceaux de requête SQL réutilisés : pourcentages de victoires Blancs / Noirs / nulles
PCT = "ROUND(100.0 * AVG(CASE WHEN {colonne} = '{valeur}' THEN 1 ELSE 0 END), 1)"
RESULTATS = ", ".join(PCT.format(colonne="winner", valeur=v) for v in ("white", "black", "draw"))
FINS = ", ".join(PCT.format(colonne="victory_status", valeur=v) for v in ("mate", "resign", "outoftime", "draw"))


def requete(sql: str, params: list | None = None) -> list[tuple]:
    """Exécute une requête DuckDB sur le CSV et retourne la liste des lignes.

    La vue `parties` est recréée à chaque appel : simple, et sans état partagé entre appels.
    """
    con = duckdb.connect()
    # CREATE VIEW n'accepte pas de paramètre lié. Ce chemin est une constante de NOTRE code
    # (jamais une valeur venant du LLM), on peut donc l'écrire dans la requête.
    chemin = CSV_PATH.replace("'", "''")
    con.execute(f"CREATE VIEW parties AS SELECT * FROM read_csv_auto('{chemin}')")
    return con.execute(sql, params or []).fetchall()


def lire_critere(texte: str) -> str:
    """Comprend le critère de classement, même si le LLM l'écrit librement ("victoires des noirs"...)."""
    t = texte.lower()
    if "noir" in t or "black" in t:
        return "noirs"
    if "blanc" in t or "white" in t:
        return "blancs"
    if "nul" in t or "draw" in t:
        return "nulles"
    return "parties"


@mcp.tool()
def stats_ouvertures(ouverture: str = "", classer_par: str = "parties", n: int = 5) -> str:
    """Résultats par OUVERTURE : nombre de parties, % de victoires des Blancs, des Noirs et % de nulles.

    - Sans `ouverture` : classement des n familles d'ouvertures. `classer_par` vaut
      "parties" (les plus jouées), "blancs" (où les Blancs gagnent le plus),
      "noirs" (où les Noirs gagnent le plus) ou "nulles".
    - Avec `ouverture` (un NOM en anglais, ex. "Sicilian", "French", "London") : statistiques de cette ouverture.
    """
    try:
        n = max(1, min(int(n), 15))  # on borne la valeur que le LLM nous donne

        # Cas 1 : une ouverture précise
        if ouverture.strip():
            nb, blancs, noirs, nulles, coups = requete(
                f"SELECT COUNT(*), {RESULTATS}, ROUND(AVG(turns), 1) FROM parties WHERE opening_name ILIKE ?",
                [f"%{ouverture.strip()}%"],  # le motif est un PARAMÈTRE : pas d'injection possible
            )[0]
            if nb:
                alerte = f" (attention : moins de {MIN_PARTIES} parties, peu fiable)" if nb < MIN_PARTIES else ""
                return (
                    f"Ouvertures dont le nom contient '{ouverture}' : {nb} parties{alerte}.\n"
                    f"Victoires Blancs : {blancs}%, victoires Noirs : {noirs}%, nulles : {nulles}%. "
                    f"Longueur moyenne : {coups} coups."
                )
            # Nom introuvable : un petit modèle passe parfois la question entière ici.
            # Plutôt que d'échouer, on en déduit le critère et on renvoie le classement.
            classer_par = f"{classer_par} {ouverture}" if lire_critere(classer_par) == "parties" else classer_par

        # Cas 2 : classement des familles d'ouvertures
        critere = lire_critere(classer_par)
        # La colonne de tri vient d'une liste fixe (pas du texte du LLM)
        colonne = {"parties": 2, "blancs": 3, "noirs": 4, "nulles": 5}[critere]
        minimum = 1 if critere == "parties" else MIN_PARTIES
        lignes = requete(
            f"""SELECT famille_ouverture, COUNT(*), {RESULTATS} FROM parties
                GROUP BY famille_ouverture HAVING COUNT(*) >= ?
                ORDER BY {colonne} DESC, famille_ouverture LIMIT ?""",
            [minimum, n],
        )
        titres = {
            "parties": f"Les {n} familles d'ouvertures les plus jouées",
            "blancs": f"Les {n} ouvertures où les Blancs gagnent le plus (au moins {MIN_PARTIES} parties)",
            "noirs": f"Les {n} ouvertures où les Noirs gagnent le plus (au moins {MIN_PARTIES} parties)",
            "nulles": f"Les {n} ouvertures avec le plus de nulles (au moins {MIN_PARTIES} parties)",
        }
        sortie = titres[critere] + " :\n"
        for rang, (nom, nb, blancs, noirs, nulles) in enumerate(lignes, 1):
            sortie += f"  {rang}. {nom} : {nb} parties ; Blancs {blancs}%, Noirs {noirs}%, nulles {nulles}%\n"
        return sortie.strip()
    except Exception as e:  # un outil ne doit jamais faire planter le serveur
        return f"Erreur dans stats_ouvertures : {e}"


@mcp.tool()
def stats_par_elo() -> str:
    """Durée et fin des parties selon le NIVEAU des joueurs (Elo moyen) : nombre moyen de coups,
    % de mats, d'abandons, de temps écoulé et de nulles, par tranche d'Elo."""
    try:
        lignes = requete(
            f"""SELECT tranche_elo, COUNT(*), ROUND(AVG(turns), 1), {FINS}
                FROM parties GROUP BY tranche_elo ORDER BY tranche_elo"""
        )
        sortie = "Durée et fin des parties selon l'Elo moyen des deux joueurs :\n"
        for tranche, nb, coups, mat, abandon, temps, nulle in lignes:
            sortie += (f"  - Elo {tranche[3:]} ({nb} parties) : {coups} coups en moyenne ; mat {mat}%, "
                       f"abandon {abandon}%, temps écoulé {temps}%, nulle {nulle}%\n")
        return sortie.strip()
    except Exception as e:
        return f"Erreur dans stats_par_elo : {e}"


@mcp.tool()
def stats_par_cadence() -> str:
    """Durée et fin des parties selon la CADENCE (bullet, blitz, rapide, classique) : nombre moyen
    de coups, % de mats, d'abandons, de temps écoulé et de nulles."""
    try:
        lignes = requete(
            f"""SELECT cadence, COUNT(*), ROUND(AVG(turns), 1), {FINS} FROM parties GROUP BY cadence
                ORDER BY CASE cadence WHEN 'bullet' THEN 1 WHEN 'blitz' THEN 2 WHEN 'rapide' THEN 3 ELSE 4 END"""
        )
        sortie = "Durée et fin des parties selon la cadence (classée sur le temps de base) :\n"
        for cadence, nb, coups, mat, abandon, temps, nulle in lignes:
            sortie += (f"  - {cadence} ({nb} parties) : {coups} coups en moyenne ; mat {mat}%, "
                       f"abandon {abandon}%, temps écoulé {temps}%, nulle {nulle}%\n")
        return sortie.strip()
    except Exception as e:
        return f"Erreur dans stats_par_cadence : {e}"


if __name__ == "__main__":
    # Lance le serveur sur le transport stdio (celui vu en cours)
    mcp.run()
