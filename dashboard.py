"""
Dashboard automatique — affiché au démarrage de l'application.

Ici, AUCUNE intervention humaine (pas de Human-in-the-Loop) : le LLM décide seul
  1. quelles sont les analyses principales à montrer (à partir des chiffres du serveur MCP),
  2. comment les dessiner (il écrit lui-même la demande de graphique).
Chaque graphique est ensuite produit par viz.generer_graphique, donc avec la REPAIR LOOP.
Un graphique qui échoue après 3 essais est simplement écarté et remplacé par la proposition suivante.

Le résultat est mis en cache (assets/dashboard_cache.json) : générer un dashboard prend plusieurs
dizaines de secondes avec un modèle local, inutile de le refaire à chaque rechargement de page.
"""
import json
import os
import re

import plotly.io as pio

import viz
from agent import appeler_tool_sync
from llm import get_llm

CACHE_PATH = os.path.join(viz.ASSETS_DIR, "dashboard_cache.json")
HTML_PATH = os.path.join(viz.ASSETS_DIR, "dashboard.html")

N_GRAPHIQUES = 4   # nombre de graphiques affichés
N_PROPOSITIONS = 7  # le LLM en propose davantage : certains peuvent échouer et être écartés

PROMPT_DECISION = """Tu construis le tableau de bord d'une application d'analyse de parties d'échecs.

Voici les chiffres calculés sur le jeu de données :
{contexte}

Décide des {n} analyses les plus importantes à montrer, chacune sous forme d'UN graphique SIMPLE
(barres, courbe ou histogramme). Les graphiques doivent être différents les uns des autres.
Colonnes disponibles : winner (white/black/draw), victory_status, turns (nombre de coups), cadence,
ecart_elo, elo_moyen, tranche_elo, famille_ouverture, annee, rated.

Réponds avec exactement {n} lignes, une par graphique, au format :
Titre court | description précise du graphique (type, ce qu'on met en X, ce qu'on mesure en Y)
Ne mets ni numéro, ni tiret, ni autre texte."""

PROMPT_LEGENDE = """Valeurs tracées dans le graphique « {titre} » :
{valeurs}

Écris UNE phrase en français qui résume ce que montrent ces valeurs. Recopie les chiffres tels quels,
n'ajoute AUCUN chiffre ni explication qui ne figure pas ci-dessus."""


def collecter_contexte() -> str:
    """Récupère les chiffres bruts auprès du serveur MCP (un appel par question métier)."""
    outils = ("stats_ouvertures", "stats_par_elo", "stats_par_cadence")
    return "\n\n".join(appeler_tool_sync(nom) for nom in outils)


def decider_analyses(contexte: str, n: int = N_PROPOSITIONS) -> list[dict]:
    """Le LLM choisit les analyses : retourne [{"titre": ..., "demande": ...}, ...]."""
    brut = get_llm().invoke(PROMPT_DECISION.format(contexte=contexte, n=n)).content
    analyses = []
    for ligne in brut.splitlines():
        ligne = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ligne).strip()   # retire numéros / puces éventuels
        if "|" in ligne:
            titre, demande = (p.strip() for p in ligne.split("|", 1))
            if titre and len(demande) > 10:
                analyses.append({"titre": titre, "demande": demande})
    return analyses


def generer_legende(titre: str, valeurs: str) -> str:
    """Une phrase de lecture du graphique, à partir des valeurs réellement tracées."""
    try:
        return get_llm().invoke(PROMPT_LEGENDE.format(titre=titre, valeurs=valeurs)).content.strip()
    except Exception:
        return ""


def generer_dashboard(n_graphiques: int = N_GRAPHIQUES) -> dict:
    """Pipeline complet. Retourne {"graphiques": [{titre, demande, figure_json, code, essais, valeurs, legende}],
    "ecartes": [{titre, erreur}]}."""
    contexte = collecter_contexte()
    propositions = decider_analyses(contexte)
    graphiques, ecartes = [], []
    for prop in propositions:
        if len(graphiques) >= n_graphiques:
            break
        res = viz.generer_graphique(prop["demande"])
        if not res["ok"]:
            ecartes.append({"titre": prop["titre"], "erreur": res["erreurs"][-1]})
            continue
        fig = res["fig"]
        valeurs = viz.valeurs_tracees(fig)
        graphiques.append({
            "titre": prop["titre"],
            "demande": prop["demande"],
            "figure_json": pio.to_json(fig),
            "code": res["code"],
            "essais": res["essais"],
            "valeurs": valeurs,
            "legende": generer_legende(prop["titre"], valeurs),
        })
    return {"graphiques": graphiques, "ecartes": ecartes, "contexte": contexte}


def sauvegarder_dashboard(dashboard: dict) -> None:
    """Cache JSON + export HTML unique (assets/dashboard.html)."""
    os.makedirs(viz.ASSETS_DIR, exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(dashboard, f, ensure_ascii=False)
    morceaux = ["<html><head><meta charset='utf-8'><title>Dashboard échecs</title></head><body>",
                "<h1>Dashboard — parties d'échecs Lichess</h1>"]
    for i, g in enumerate(dashboard["graphiques"]):
        fig = pio.from_json(g["figure_json"])
        morceaux.append(f"<h2>{g['titre']}</h2><p>{g['legende']}</p>")
        morceaux.append(fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))
    morceaux.append("</body></html>")
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(morceaux))


def charger_dashboard() -> dict | None:
    """Relit le dashboard en cache, ou None s'il n'existe pas encore."""
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return None
