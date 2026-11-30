"""
Étape 5 — Interface Streamlit (séance 8) : chat + analyse autonome + Human-in-the-Loop (séance 9).

Lancement : python -m streamlit run app.py

Deux modes d'usage :
  1. CHAT : l'utilisateur pose une question, l'agent (agent.py) appelle ses tools MCP et répond ;
     s'il génère un graphique (make_chart), il est affiché sous la réponse.
  2. ANALYSE AUTONOME + HITL : le bouton « Analyser les tendances » demande à l'agent de trouver ce qui
     ressort des données, puis PROPOSE 3 graphiques. L'humain CHOISIT, puis VALIDE / MODIFIE / ANNULE
     avant la génération (Human-in-the-Loop : une personne garde la main avant l'action).

Streamlit relance tout le script à chaque clic : ce qui doit survivre est stocké dans st.session_state.
"""
import json
import os
import re
import urllib.request
import uuid

import plotly.io as pio
import streamlit as st

import viz
from agent import run_agent_sync   # version bloquante de run_agent (voir agent.py)
from llm import get_llm

st.set_page_config(page_title="Assistant Échecs", page_icon="♟️", layout="wide")

# Menu de graphiques SIMPLES, que le petit modèle sait générer de façon fiable (voir viz.py).
# Le LLM choisit les 3 plus pertinents : on garde le contrôle sur ce qui est faisable.
MENU_GRAPHIQUES = [
    # Question 1 : ouvertures
    "barres des 8 ouvertures les plus jouées",
    "barres groupées du pourcentage de victoires blanches, noires et nulles pour les 5 ouvertures les plus jouées",
    # Question 2 : niveau des joueurs
    "barres groupées du pourcentage de chaque fin de partie par tranche d'Elo",
    "barres du nombre moyen de coups par tranche d'Elo",
    # Question 3 : cadence
    "barres du nombre moyen de coups par cadence",
    "barres groupées du pourcentage de chaque fin de partie par cadence",
]
PROPOSITIONS_DEFAUT = MENU_GRAPHIQUES[:3]


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def ollama_disponible() -> bool:
    """Vérifie que le LLM répond (Ollama par défaut) pour afficher une erreur claire sinon."""
    base_url = os.environ.get("CHESS_BASE_URL", "http://localhost:11434/v1")
    try:
        urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=3)
        return True
    except Exception:
        return False


def derniere_figure():
    """Relit la dernière figure sauvegardée par viz.make_chart / viz.sauvegarder."""
    if os.path.exists(viz.DERNIER_GRAPHIQUE_JSON):
        with open(viz.DERNIER_GRAPHIQUE_JSON, encoding="utf-8") as f:
            return pio.from_json(f.read())
    return None


def proposer_graphiques(texte_tendances: str) -> list[str]:
    """Demande au LLM de choisir, dans le menu, les 3 graphiques qui illustrent le mieux les tendances."""
    menu = "\n".join(f"{i}. {g}" for i, g in enumerate(MENU_GRAPHIQUES, 1))
    prompt = (
        f"Voici des tendances trouvées dans des parties d'échecs :\n{texte_tendances}\n\n"
        f"Voici une liste de graphiques possibles :\n{menu}\n\n"
        "Choisis les 3 graphiques les plus pertinents pour illustrer ces tendances. "
        "Réponds UNIQUEMENT par 3 numéros séparés par des virgules (exemple : 1,3,5)."
    )
    try:
        brut = get_llm().invoke(prompt).content
        numeros = []
        for n in re.findall(r"\d+", brut):
            if 1 <= int(n) <= len(MENU_GRAPHIQUES) and int(n) not in numeros:
                numeros.append(int(n))
        if len(numeros) >= 3:
            return [MENU_GRAPHIQUES[n - 1] for n in numeros[:3]]
    except Exception:
        pass
    return PROPOSITIONS_DEFAUT   # repli si le LLM ne répond pas correctement


def chiffres_des_tools(etapes: list[dict]) -> str:
    """Texte brut renvoyé par les tools d'analyse pendant le dernier tour."""
    return "\n\n".join(e["contenu"] for e in etapes if e["type"] == "resultat" and e["tool"].startswith("stats_"))


def afficher_chiffres(chiffres: str):
    """Affiche les résultats bruts sous la réponse : le petit modèle peut mal les recopier,
    l'utilisateur a ainsi toujours les bonnes valeurs sous les yeux."""
    if chiffres:
        with st.expander("📊 Chiffres calculés par les tools (référence)", expanded=True):
            st.text(chiffres)


def afficher_resultat_graphique(res: dict):
    """Affiche le résultat de viz.generer_graphique : figure + infos sur la repair loop."""
    if res["ok"]:
        st.plotly_chart(res["fig"], width="stretch")
        st.caption(f"Graphique généré en {res['essais']} essai(s) (repair loop, maximum {viz.MAX_ESSAIS}).")
        if res["erreurs"]:
            with st.expander("Erreurs corrigées par la repair loop"):
                for i, e in enumerate(res["erreurs"], 1):
                    st.code(f"Essai {i} : {e}")
    else:
        st.error(f"Impossible de générer ce graphique après {res['essais']} essais. "
                 f"Dernière erreur : {res['erreurs'][-1]}")
    with st.expander("Code Plotly généré par le LLM"):
        st.code(res["code"], language="python")


# ---------------------------------------------------------------------------
# État de la session
# ---------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())   # une conversation = une mémoire
    st.session_state.historique = []                  # messages affichés dans le chat
    st.session_state.etape_hitl = None               # None | "choix" | "validation" | "resultat"
    st.session_state.propositions = []
    st.session_state.choix = None
    st.session_state.resultat_hitl = None

st.title("♟️ Assistant d'analyse de parties d'échecs")
st.caption("Jeu de données : 19 113 parties Lichess (2013-2017) — Kaggle datasnaek/chess. "
           "Agent LangGraph + serveur MCP + graphiques Plotly.")

if not ollama_disponible():
    st.error("Le modèle de langage est injoignable. Lancez `ollama serve` (puis `ollama pull llama3.2`), "
             "ou définissez CHESS_BASE_URL / CHESS_MODEL pour un autre fournisseur.")
    st.stop()

# ---------------------------------------------------------------------------
# Barre latérale : analyse autonome + HITL
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Analyse autonome")
    st.write("L'agent cherche les tendances, puis vous choisissez le graphique à produire.")
    if st.button("🔎 Analyser les tendances", width="stretch"):
        with st.spinner("L'agent analyse le jeu de données…"):
            try:
                texte, etapes = run_agent_sync(
                    "Quelles sont les tendances principales de ce jeu de données ?", st.session_state.thread_id)
                st.session_state.historique.append(("assistant", texte, None, chiffres_des_tools(etapes)))
                st.session_state.propositions = proposer_graphiques(texte)
                st.session_state.etape_hitl = "choix"
            except Exception as e:
                st.error(f"Erreur pendant l'analyse (serveur MCP ou LLM) : {e}")
    if st.button("🗑️ Nouvelle conversation", width="stretch"):
        for cle in list(st.session_state.keys()):
            del st.session_state[cle]
        st.rerun()

# ---------------------------------------------------------------------------
# Human-in-the-Loop : choix -> validation -> résultat
# ---------------------------------------------------------------------------
if st.session_state.etape_hitl == "choix":
    st.subheader("1️⃣ Quel graphique voulez-vous ?")
    st.session_state.choix = st.radio("L'agent propose :", st.session_state.propositions)
    if st.button("Continuer avec ce choix"):
        st.session_state.etape_hitl = "validation"
        st.rerun()

elif st.session_state.etape_hitl == "validation":
    st.subheader("2️⃣ Valider, modifier ou annuler")
    demande = st.text_input("Demande envoyée au LLM (modifiable) :", st.session_state.choix)
    col1, col2 = st.columns(2)
    if col1.button("✅ Valider et générer"):
        with st.spinner("Génération du graphique (avec repair loop)…"):
            st.session_state.resultat_hitl = viz.generer_graphique(demande)
        st.session_state.etape_hitl = "resultat"
        st.rerun()
    if col2.button("❌ Annuler"):
        st.session_state.etape_hitl = None
        st.rerun()

elif st.session_state.etape_hitl == "resultat":
    st.subheader("3️⃣ Résultat")
    afficher_resultat_graphique(st.session_state.resultat_hitl)
    if st.button("Terminer"):
        st.session_state.etape_hitl = None
        st.rerun()

# ---------------------------------------------------------------------------
# Chat avec historique
# ---------------------------------------------------------------------------
st.divider()
for role, texte, figure, chiffres in st.session_state.historique:
    with st.chat_message(role):
        st.write(texte)
        afficher_chiffres(chiffres)
        if figure is not None:
            st.plotly_chart(figure, width="stretch")

question = st.chat_input("Posez une question sur les parties (ex. « Quelle ouverture gagne le plus ? »)")
if question:
    st.session_state.historique.append(("user", question, None, ""))
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("L'agent réfléchit…"):
            try:
                avant = os.path.getmtime(viz.DERNIER_GRAPHIQUE_JSON) if os.path.exists(viz.DERNIER_GRAPHIQUE_JSON) else 0
                reponse, etapes = run_agent_sync(question, st.session_state.thread_id)
                apres = os.path.getmtime(viz.DERNIER_GRAPHIQUE_JSON) if os.path.exists(viz.DERNIER_GRAPHIQUE_JSON) else 0
                figure = derniere_figure() if apres > avant else None  # nouveau graphique créé pendant ce tour ?
            except Exception as e:
                reponse, etapes, figure = f"Erreur (serveur MCP ou LLM indisponible ?) : {e}", [], None
        st.write(reponse)
        chiffres = chiffres_des_tools(etapes)
        afficher_chiffres(chiffres)
        if figure is not None:
            st.plotly_chart(figure, width="stretch")
        if etapes:
            with st.expander("Étapes de l'agent (tools appelés)"):
                for e in etapes:
                    if e["type"] == "appel":
                        st.markdown(f"▶ **{e['tool']}** `{json.dumps(e['args'], ensure_ascii=False)}`")
                    else:
                        st.text(f"◀ {e['contenu'][:400]}")
    st.session_state.historique.append(("assistant", reponse, figure, chiffres))
