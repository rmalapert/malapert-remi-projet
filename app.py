"""
Étape 5 — Interface Streamlit (séance 8).

Lancement : python -m streamlit run app.py

Trois pages (menu à gauche) :
  1. TABLEAU DE BORD : le LLM décide seul des graphiques des 3 questions métier (dashboard.py).
  2. DISCUTER : l'agent (agent.py) appelle ses tools MCP et répond ; s'il génère un graphique
     (make_chart), il est affiché sous la réponse.
  3. ANALYSE GUIDÉE (Human-in-the-Loop, séance 9) : l'agent cherche les tendances puis PROPOSE
     3 graphiques ; l'humain CHOISIT, puis VALIDE / MODIFIE / ANNULE avant la génération.

Streamlit relance tout le script à chaque clic : ce qui doit survivre est stocké dans st.session_state.
"""
import json
import os
import re
import urllib.request
import uuid

import plotly.io as pio
import streamlit as st

import dashboard
import theme
import viz
from agent import appeler_tool_sync, run_agent_sync   # versions bloquantes (voir agent.py)
from llm import get_llm

st.set_page_config(page_title="Assistant Échecs", page_icon="♟️", layout="wide")

PAGE_DASHBOARD = "♜ Tableau de bord"
PAGE_CHAT = "♞ Discuter avec les données"
PAGE_HITL = "♝ Analyse guidée"

# Menu de l'analyse guidée. La valeur indique si le petit modèle a réussi cette demande lors de nos tests :
# on l'affiche à l'utilisateur au lieu de le cacher.
MENU_GRAPHIQUES = {
    # Question 1 : ouvertures
    "barres des 8 valeurs les plus fréquentes de famille_ouverture : x = famille_ouverture, "
    "y = nombre de parties": True,
    "barres du pourcentage de victoires des Noirs pour les 5 ouvertures les plus jouées": False,
    # Question 2 : niveau des joueurs
    "barres du nombre moyen de coups par tranche d'Elo": True,
    "barres du pourcentage de parties abandonnées par tranche d'Elo": False,
    # Question 3 : cadence
    "barres du nombre moyen de coups par cadence": True,
    "barres du pourcentage de parties finies au temps par cadence": False,
}
PROPOSITIONS_DEFAUT = [demande for demande, fiable in MENU_GRAPHIQUES.items() if fiable]

# Questions proposées sous forme de boutons sur la page de discussion
EXEMPLES = [
    ("♘ Ouvertures", "Quelles sont les 5 ouvertures les plus jouées ?"),
    ("♕ Niveau", "Comment le niveau des joueurs change-t-il la durée des parties ?"),
    ("♗ Deux tools", "Compare la fin des parties selon le niveau Elo et selon la cadence."),
    ("♖ Graphique", "Fais un graphique en barres du nombre moyen de coups par cadence."),
]


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def llm_disponible() -> bool:
    """Vérifie que le LLM répond (Ollama par défaut) pour afficher une erreur claire sinon."""
    base_url = os.environ.get("CHESS_BASE_URL", "http://localhost:11434/v1")
    try:
        urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=3)
        return True
    except Exception:
        return False


@st.cache_data
def indicateurs() -> dict:
    """Quelques chiffres généraux, calculés directement avec pandas (pas par le LLM)."""
    df = viz.charger_donnees()
    parts = df["winner"].value_counts(normalize=True) * 100
    return {
        "Parties": f"{len(df):,}".replace(",", " "),
        "Victoires Blancs": f"{parts['white']:.1f} %",
        "Victoires Noirs": f"{parts['black']:.1f} %",
        "Nulles": f"{parts['draw']:.1f} %",
        "Coups en moyenne": f"{df['turns'].mean():.1f}",
    }


@st.cache_data(show_spinner=False)
def chiffres_reference() -> str:
    """Résultats des 3 tools MCP : servent à vérifier un graphique généré par le LLM."""
    return "\n\n".join(appeler_tool_sync(q["tool"]) for q in dashboard.QUESTIONS)


def derniere_figure():
    """Relit la dernière figure sauvegardée par viz.make_chart / viz.sauvegarder."""
    if os.path.exists(viz.DERNIER_GRAPHIQUE_JSON):
        with open(viz.DERNIER_GRAPHIQUE_JSON, encoding="utf-8") as f:
            return pio.from_json(f.read())
    return None


def date_dernier_graphique() -> float:
    return os.path.getmtime(viz.DERNIER_GRAPHIQUE_JSON) if os.path.exists(viz.DERNIER_GRAPHIQUE_JSON) else 0


def proposer_graphiques(texte_tendances: str) -> list[str]:
    """Demande au LLM de choisir, dans le menu, les 3 graphiques qui illustrent le mieux les tendances."""
    demandes = list(MENU_GRAPHIQUES)
    menu = "\n".join(f"{i}. {g}" for i, g in enumerate(demandes, 1))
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
            if 1 <= int(n) <= len(demandes) and int(n) not in numeros:
                numeros.append(int(n))
        if len(numeros) >= 3:
            choix = [demandes[n - 1] for n in numeros[:3]]
            if not any(MENU_GRAPHIQUES[c] for c in choix):
                choix[-1] = PROPOSITIONS_DEFAUT[0]   # toujours au moins un graphique fiable à choisir
            return choix
    except Exception:
        pass
    return PROPOSITIONS_DEFAUT   # repli si le LLM ne répond pas correctement


def chiffres_des_tools(etapes: list[dict]) -> str:
    """Texte brut renvoyé par les tools d'analyse pendant le dernier tour."""
    return "\n\n".join(e["contenu"] for e in etapes if e["type"] == "resultat" and e["tool"].startswith("stats_"))


def message(role: str, texte: str, figure=None, etapes: list | None = None) -> dict:
    """Un message du chat, tel qu'il est gardé dans l'historique."""
    return {"role": role, "texte": texte, "figure": figure, "etapes": etapes or []}


def tracer(figure, cle: str):
    """Affiche un graphique aux couleurs du thème (theme=None : Streamlit ne remplace pas nos couleurs)."""
    st.plotly_chart(theme.habiller(figure), width="stretch", key=cle, theme=None)


def avatar(role: str) -> str:
    return "♟️" if role == "assistant" else "👤"


def afficher_message(numero: int, msg: dict):
    with st.chat_message(msg["role"], avatar=avatar(msg["role"])):
        st.write(msg["texte"])
        if msg["figure"] is not None:
            tracer(msg["figure"], f"chat_{numero}")
        # Le petit modèle peut mal recopier les chiffres : on montre toujours ceux des tools
        chiffres = chiffres_des_tools(msg["etapes"])
        if chiffres:
            with st.expander("📊 Chiffres calculés par les tools (référence)", expanded=True):
                st.text(chiffres)
        if msg["etapes"]:
            with st.expander("🔍 Étapes de l'agent (tools appelés)"):
                for e in msg["etapes"]:
                    if e["type"] == "appel":
                        st.markdown(f"▶ **{e['tool']}** `{json.dumps(e['args'], ensure_ascii=False)}`")
                    else:
                        st.text(f"◀ {e['contenu'][:400]}")


def afficher_resultat_graphique(res: dict):
    """Affiche le résultat de viz.generer_graphique : figure + infos sur la repair loop."""
    if res["ok"]:
        tracer(res["fig"], "hitl")
        st.caption(f"Graphique généré en {res['essais']} essai(s) (repair loop, maximum {viz.MAX_ESSAIS}).")
        st.info("La repair loop corrige les plantages, pas les erreurs de calcul : "
                "comparez avec les chiffres de référence ci-dessous.")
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
# Page 1 : tableau de bord (100 % décidé par le LLM, sans intervention humaine)
# ---------------------------------------------------------------------------
def afficher_carte(question: dict, carte: dict):
    if carte["ok"]:
        figure = pio.from_json(carte["figure_json"])
        figure.update_layout(height=380)
        tracer(figure, f"carte_{question['cle']}")
        st.caption(f"Graphique retenu : « {carte['demande']} » · {carte['essais']} essai(s)")
    else:
        st.warning("Le LLM n'a produit aucun graphique exploitable. "
                   "Les chiffres ci-dessous répondent à la question.")
    with st.expander("📊 Chiffres de référence (tool MCP)"):
        st.text(carte["chiffres"])
    with st.expander("🔍 Code généré et graphiques écartés"):
        if carte["ok"]:
            st.code(carte["code"], language="python")
        for rejet in carte["ecartes"]:
            st.write(f"Écarté : {rejet}")


def page_tableau_de_bord():
    for colonne, (nom, valeur) in zip(st.columns(5), indicateurs().items()):
        colonne.metric(nom, valeur, border=True)

    texte, bouton = st.columns([4, 1], vertical_alignment="center")
    texte.caption("Pour chaque question, le LLM choisit un graphique parmi ceux possibles puis écrit son code, "
                  "sans validation humaine.")
    if bouton.button("Régénérer", icon=":material/refresh:", width="stretch"):
        dashboard.effacer_cache()
        st.rerun()

    cartes = dashboard.charger_cache()
    haut = st.container()                      # les ouvertures prennent toute la largeur (noms longs)
    gauche, droite = st.columns(2)
    for question, zone in zip(dashboard.QUESTIONS, [haut, gauche, droite]):
        with zone.container(border=True, key=f"panneau_{question['cle']}"):
            st.subheader(question["titre"])
            st.caption(question["question"])
            cle = question["cle"]
            if cle not in cartes:
                try:
                    with st.spinner("Le LLM prépare ce graphique (jusqu'à quelques minutes)…"):
                        cartes[cle] = dashboard.generer_carte(question)
                    dashboard.sauvegarder_cache(cartes)   # sauvegarde après chaque carte
                except Exception as e:
                    st.error(f"Génération impossible (serveur MCP ou LLM) : {e}")
                    continue
            afficher_carte(question, cartes[cle])


# ---------------------------------------------------------------------------
# Page 2 : discussion avec l'agent
# ---------------------------------------------------------------------------
def page_discussion():
    st.caption("Posez une question, ou essayez un exemple. L'agent choisit les tools à appeler.")
    exemple = None
    for colonne, (libelle, question) in zip(st.columns(len(EXEMPLES)), EXEMPLES):
        if colonne.button(libelle, help=question, width="stretch"):
            exemple = question

    for numero, msg in enumerate(st.session_state.historique):
        afficher_message(numero, msg)

    question = st.chat_input("Posez une question sur les parties") or exemple
    if question:
        st.session_state.historique.append(message("user", question))
        with st.chat_message("user", avatar=avatar("user")):
            st.write(question)
        with st.chat_message("assistant", avatar=avatar("assistant")):
            with st.spinner("L'agent réfléchit…"):
                try:
                    avant = date_dernier_graphique()
                    reponse, etapes = run_agent_sync(question, st.session_state.thread_id)
                    # nouveau graphique créé pendant ce tour ?
                    figure = derniere_figure() if date_dernier_graphique() > avant else None
                except Exception as e:
                    reponse, etapes, figure = f"Erreur (serveur MCP ou LLM indisponible ?) : {e}", [], None
        st.session_state.historique.append(message("assistant", reponse, figure, etapes))
        st.rerun()   # un seul chemin d'affichage : l'historique


# ---------------------------------------------------------------------------
# Page 3 : analyse autonome + Human-in-the-Loop
# ---------------------------------------------------------------------------
ETAPES_HITL = {None: "1. Analyse", "choix": "2. Choix", "validation": "3. Validation", "resultat": "4. Résultat"}


def aller_a(etape: str | None):
    st.session_state.etape_hitl = etape
    st.rerun()


def page_analyse_guidee():
    etape = st.session_state.etape_hitl
    st.markdown("  →  ".join(f"**:primary[{nom}]**" if cle == etape else nom for cle, nom in ETAPES_HITL.items()))

    if etape is None:
        st.write("L'agent cherche les tendances des données. Vous choisissez ensuite le graphique, "
                 "et rien n'est généré sans votre validation.")
        if st.button("Analyser les tendances", icon=":material/search:", type="primary"):
            with st.spinner("L'agent analyse le jeu de données (quelques minutes avec un modèle local)…"):
                try:
                    texte, etapes = run_agent_sync(
                        "Quelles sont les tendances principales de ce jeu de données ?",
                        st.session_state.thread_id)
                    msg = message("assistant", texte, None, etapes)
                    st.session_state.historique.append(msg)   # visible aussi dans la discussion
                    st.session_state.tendances = msg
                    st.session_state.propositions = proposer_graphiques(texte)
                except Exception as e:
                    st.error(f"Erreur pendant l'analyse (serveur MCP ou LLM) : {e}")
                    return
            aller_a("choix")
        return

    with st.container(border=True, key="panneau_tendances"):
        st.markdown("**Tendances trouvées par l'agent**")
        afficher_message(-1, st.session_state.tendances)

    if etape == "choix":
        st.subheader("Quel graphique voulez-vous ?")
        st.session_state.choix = st.radio(
            "L'agent propose :", st.session_state.propositions,
            format_func=lambda d: ("✅ " if MENU_GRAPHIQUES.get(d) else "⚠️ ") + d)
        st.caption("✅ réussi lors de nos tests · ⚠️ le modèle échoue ou se trompe souvent")
        continuer, annuler = st.columns(2)
        if continuer.button("Continuer avec ce choix", type="primary", width="stretch"):
            aller_a("validation")
        if annuler.button("Annuler", icon=":material/close:", width="stretch"):
            aller_a(None)

    elif etape == "validation":
        st.subheader("Valider, modifier ou annuler")
        demande = st.text_area("Demande envoyée au LLM (modifiable) :", st.session_state.choix)
        valider, annuler = st.columns(2)
        if valider.button("Valider et générer", icon=":material/check:", type="primary", width="stretch"):
            with st.spinner("Génération du graphique (avec repair loop)…"):
                try:
                    st.session_state.resultat_hitl = viz.generer_graphique(demande)
                except Exception as e:
                    st.error(f"Génération impossible (LLM indisponible ?) : {e}")
                    return
            aller_a("resultat")
        if annuler.button("Annuler", icon=":material/close:", width="stretch"):
            aller_a(None)

    elif etape == "resultat":
        afficher_resultat_graphique(st.session_state.resultat_hitl)
        with st.expander("📊 Chiffres de référence (tools MCP)"):
            try:
                st.text(chiffres_reference())
            except Exception as e:
                st.error(f"Serveur MCP indisponible : {e}")
        if st.button("Terminer", type="primary"):
            aller_a(None)


# ---------------------------------------------------------------------------
# État de la session
# ---------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())   # une conversation = une mémoire
    st.session_state.historique = []                  # messages affichés dans le chat
    st.session_state.etape_hitl = None               # None | "choix" | "validation" | "resultat"
    st.session_state.tendances = None
    st.session_state.propositions = []
    st.session_state.choix = None
    st.session_state.resultat_hitl = None

# ---------------------------------------------------------------------------
# Barre latérale et affichage de la page choisie
# ---------------------------------------------------------------------------
theme.appliquer()

with st.sidebar:
    st.title("♚ Échecs")
    page = st.radio("Navigation", [PAGE_DASHBOARD, PAGE_CHAT, PAGE_HITL], key="page", label_visibility="collapsed")
    st.divider()
    if st.button("Nouvelle conversation", icon=":material/delete:", width="stretch"):
        for cle in list(st.session_state.keys()):
            if cle != "page":
                del st.session_state[cle]
        st.rerun()
    with st.expander("Comment ça marche ?"):
        st.markdown(
            "- **Serveur MCP** : 3 tools calculent les chiffres (DuckDB).\n"
            "- **Agent** : le LLM choisit les tools et rédige la réponse.\n"
            "- **Graphiques** : le LLM écrit le code Plotly ; en cas de plantage, l'erreur lui est "
            "renvoyée (repair loop).\n"
            "- **Human-in-the-Loop** : vous validez avant la génération.")
    st.caption(f"Modèle : {os.environ.get('CHESS_MODEL', 'llama3.2')}  \n"
               "Données : Lichess 2013-2017, Kaggle datasnaek/chess")

theme.banniere(page)

if not llm_disponible():
    st.error("Le modèle de langage est injoignable. Lancez `ollama serve` (puis `ollama pull llama3.2`), "
             "ou définissez CHESS_BASE_URL / CHESS_MODEL pour un autre fournisseur.")
    if page != PAGE_DASHBOARD:   # le tableau de bord déjà généré reste consultable
        st.stop()

{PAGE_DASHBOARD: page_tableau_de_bord, PAGE_CHAT: page_discussion, PAGE_HITL: page_analyse_guidee}[page]()
