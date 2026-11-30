"""
Tableau de bord automatique — affiché à l'ouverture de l'application.

Ici, AUCUNE intervention humaine (pas de Human-in-the-Loop). Pour chacune des 3 questions métier :
  1. on demande les chiffres au serveur MCP (un tool par question) ;
  2. le LLM CHOISIT, au vu de ces chiffres, le graphique qui répond le mieux à la question ;
  3. le LLM ÉCRIT le code de ce graphique (viz.generer_graphique, donc avec la REPAIR LOOP) ;
  4. un contrôle automatique écarte les graphiques vides ou illisibles ; on essaie alors l'autre.

Pourquoi une liste de graphiques possibles ? Lors de nos essais, quand le petit modèle formulait
librement ses demandes, il demandait des graphiques hors sujet ou qu'il ne savait pas programmer.
La liste ne contient que des nombres de parties et des moyennes ; les pourcentages, qu'il calcule mal,
restent visibles dans les chiffres de référence.

Le résultat est gardé dans assets/dashboard_cache.json : avec un modèle local, la génération prend du
temps, inutile de la refaire à chaque ouverture.
"""
import json
import math
import os
import re

import plotly.io as pio

import viz
from agent import appeler_tool_sync
from llm import get_llm

CACHE_PATH = os.path.join(viz.ASSETS_DIR, "dashboard_cache.json")

MAX_BARRES = 15       # au-delà, un graphique à barres devient illisible

# Une entrée par question métier : le tool MCP qui donne les chiffres et les graphiques possibles
QUESTIONS = [
    {"cle": "ouvertures", "titre": "♟️ Les ouvertures",
     "question": "Quelles sont les ouvertures les plus jouées, et avec quels résultats ?",
     "tool": "stats_ouvertures",
     "options": [
         "barres des 8 valeurs les plus fréquentes de famille_ouverture : x = famille_ouverture, "
         "y = nombre de parties",
         "barres du nombre moyen de coups pour les 8 valeurs les plus fréquentes de famille_ouverture",
     ]},
    {"cle": "niveau", "titre": "🎓 Le niveau des joueurs",
     "question": "Comment le niveau des joueurs change-t-il la durée et la fin des parties ?",
     "tool": "stats_par_elo",
     "options": [
         "barres du nombre de parties par tranche d'Elo",
         "barres du nombre moyen de coups par tranche d'Elo",
     ]},
    {"cle": "cadence", "titre": "⏱️ La cadence",
     "question": "Quelle est la durée moyenne et la répartition des fins de partie selon la cadence ?",
     "tool": "stats_par_cadence",
     "options": [
         "barres du nombre de parties par cadence",
         "barres du nombre moyen de coups par cadence",
     ]},
]

PROMPT_DECISION = """Tu construis le tableau de bord d'une application d'analyse de parties d'échecs.

Question métier : {question}
Chiffres calculés par le serveur d'analyse :
{chiffres}

Graphiques possibles :
{menu}

Lequel répond le mieux à la question ? Réponds uniquement par son numéro."""


def decider_analyses(question: dict, chiffres: str) -> list[str]:
    """Le LLM choisit un graphique : retourne les demandes, celle choisie en premier, les autres en secours."""
    options = question["options"]
    menu = "\n".join(f"{i}. {demande}" for i, demande in enumerate(options, 1))
    prompt = PROMPT_DECISION.format(question=question["question"], chiffres=chiffres, menu=menu)
    trouve = re.search(r"\d+", get_llm().invoke(prompt).content)
    numero = int(trouve.group(0)) if trouve else 1
    choix = options[numero - 1] if 1 <= numero <= len(options) else options[0]
    return [choix] + [demande for demande in options if demande != choix]


def controler(fig) -> str | None:
    """Contrôle automatique d'un graphique qui s'est exécuté. Retourne la raison du rejet, ou None.

    La repair loop ne voit que les plantages : on ajoute ici un filet contre les graphiques vides ou
    illisibles. Il ne garantit PAS que les valeurs sont justes.
    """
    if not fig.data:
        return "graphique sans aucune donnée"
    trace = fig.data[0]
    valeurs = trace.x if getattr(trace, "orientation", None) == "h" else trace.y
    if valeurs is None:
        return "aucune valeur calculée"
    valeurs = list(valeurs)
    if not 2 <= len(valeurs) <= MAX_BARRES:
        return f"{len(valeurs)} valeurs tracées (attendu : entre 2 et {MAX_BARRES})"
    try:
        if any(not math.isfinite(float(v)) for v in valeurs):
            return "valeurs manquantes"
    except (TypeError, ValueError):
        return "les valeurs tracées ne sont pas des nombres"
    return None


def generer_carte(question: dict) -> dict:
    """Produit le graphique d'une question : chiffres (MCP) -> choix (LLM) -> graphique (repair loop)."""
    chiffres = appeler_tool_sync(question["tool"])
    ecartes = []
    for demande in decider_analyses(question, chiffres):
        res = viz.generer_graphique(demande)
        raison = controler(res["fig"]) if res["ok"] else res["erreurs"][-1]
        if raison:
            ecartes.append(f"« {demande} » : {raison}")
            continue
        return {"ok": True, "demande": demande, "figure_json": pio.to_json(res["fig"]),
                "code": res["code"], "essais": res["essais"], "chiffres": chiffres, "ecartes": ecartes}
    return {"ok": False, "chiffres": chiffres, "ecartes": ecartes}


def charger_cache() -> dict:
    """Relit les cartes déjà générées : {clé de la question: carte}. Dictionnaire vide si rien."""
    try:
        with open(CACHE_PATH, encoding="utf-8") as f:
            return json.load(f).get("cartes", {})
    except (OSError, ValueError):
        return {}


def sauvegarder_cache(cartes: dict) -> None:
    os.makedirs(viz.ASSETS_DIR, exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump({"cartes": cartes}, f, ensure_ascii=False)


def effacer_cache() -> None:
    if os.path.exists(CACHE_PATH):
        os.remove(CACHE_PATH)
