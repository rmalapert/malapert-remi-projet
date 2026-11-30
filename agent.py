"""
Étape 4 — Agent ReAct connecté au serveur MCP (séances 9 et 10).

Ce que fait ce module :
- lance le serveur MCP (mcp_chess_server.py) en sous-processus via le transport stdio, avec
  `sys.executable` (le même Python que l'application, jamais "python" en dur) ;
- récupère ses tools (MultiServerMCPClient) et y ajoute le tool LOCAL `make_chart` (viz.py) ;
- crée l'agent avec `create_agent` (qui remplace `create_react_agent`, obsolète) ;
- lui donne un SYSTEM PROMPT (comportement imposé) et une MÉMOIRE (MemorySaver) pour que les
  questions de suivi fonctionnent ;
- expose `run_agent(question, thread_id) -> (reponse, etapes)` utilisée par le notebook et Streamlit.

Boucle ReAct (S9) : le LLM RAISONNE -> choisit un tool (ACTION) -> reçoit le résultat (OBSERVATION)
-> recommence jusqu'à pouvoir répondre.
"""
import asyncio
import os
import re
import sys
import threading

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver

from llm import get_llm
from viz import make_chart

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_PATH = os.path.join(BASE_DIR, "mcp_chess_server.py")

# Dans Jupyter, sys.stderr n'a pas de vrai descripteur de fichier, ce qui empêche de lancer le
# sous-processus MCP. On redirige vers le vrai stderr du processus (sans effet hors Jupyter).
try:
    sys.stderr.fileno()
except Exception:
    sys.stderr.fileno = lambda: sys.__stderr__.fileno()

# Le system prompt impose un ORDRE d'appel des tools et interdit d'inventer des chiffres.
SYSTEM_PROMPT = """Tu es un assistant d'analyse de parties d'échecs Lichess (19 000 parties, 2013-2017).
Tu réponds TOUJOURS en français, de façon concise.

Règles :
1. Tu ne connais RIEN des données par toi-même : pour tout chiffre, tu DOIS appeler un outil d'analyse.
   Tu n'inventes jamais un nombre, un pourcentage ou un nom d'ouverture.
2. Choix de l'outil :
   - ouvertures -> stats_ouvertures. `classer_par` vaut "parties", "blancs", "noirs" ou "nulles" selon ce
     que l'utilisateur veut classer. Laisse `ouverture` VIDE pour un classement ; remplis-le seulement
     avec un nom d'ouverture cité par l'utilisateur.
   - niveau des joueurs, Elo, débutants, forts joueurs -> stats_par_elo
   - cadence, bullet, blitz, rapide, classique -> stats_par_cadence
   - question qui touche PLUSIEURS sujets, ou « les tendances » -> appelle CHAQUE outil concerné, l'un
     après l'autre (pour les tendances : les trois), puis réponds.
3. {regle_graphique}
4. Si la question n'a rien à voir avec ces parties d'échecs, réponds poliment que tu ne peux parler que
   des parties d'échecs du jeu de données, et n'appelle aucun outil.
5. Pour une question de suivi (« et pour les débutants ? »), appuie-toi sur la conversation précédente.
6. Termine par une phrase d'interprétation basée UNIQUEMENT sur les chiffres renvoyés par les outils
   (recopie-les tels quels). N'ajoute aucune explication, aucun chiffre ni aucune comparaison qui ne
   figure pas dans ces résultats.
"""

# Règle 3 du system prompt : elle dépend de la présence ou non du tool make_chart (voir _build_agent).
REGLE_AVEC_GRAPHIQUE = (
    "Ordre pour un graphique : d'abord un outil d'analyse pour obtenir les chiffres, PUIS make_chart\n"
    "   (une seule fois) avec une demande précise en français."
)
REGLE_SANS_GRAPHIQUE = "Aucun graphique n'est demandé : réponds uniquement par du texte."

# Mots qui montrent que l'utilisateur veut un graphique. C'est le CODE qui décide de proposer make_chart :
# un petit modèle respecte mal une consigne du type « seulement si on te le demande ».
MOTS_GRAPHIQUE = re.compile(
    r"\b(graph\w*|courbes?|barres?|histogrammes?|diagrammes?|camembert|nuage de points|visualis\w*|"
    r"trace[rz]?|dessin\w*|plot|chart|boxplot)\b",
    re.IGNORECASE,
)


def demande_un_graphique(question: str) -> bool:
    """Vrai si la question réclame explicitement un graphique."""
    return bool(MOTS_GRAPHIQUE.search(question))


# La MÉMOIRE doit survivre entre deux questions : elle est donc globale au process
# (clé = thread_id). L'agent, lui, est reconstruit à chaque question (voir _build_agent).
_MEMOIRE = MemorySaver()


def _client_mcp() -> MultiServerMCPClient:
    """Client MCP vers notre serveur d'échecs (lancé en sous-processus, transport stdio)."""
    return MultiServerMCPClient({
        "chess": {
            "command": sys.executable,       # le Python courant, pas "python" en dur
            "args": [SERVER_PATH],
            "transport": "stdio",            # échanges JSON par l'entrée/sortie standard
        }
    })


def _texte(contenu) -> str:
    """Texte lisible d'un résultat de tool. Le contenu MCP arrive sous forme de blocs
    [{'type': 'text', 'text': ...}], un tool local renvoie directement une chaîne."""
    if isinstance(contenu, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in contenu)
    return str(contenu)


async def appeler_tool(nom: str, args: dict | None = None) -> str:
    """Appelle directement UN tool MCP (sans passer par l'agent) et retourne son texte.
    Sert au dashboard : on veut les chiffres bruts du serveur pour les donner au LLM."""
    outils = await _client_mcp().get_tools()
    outil = next(t for t in outils if t.name == nom)
    return _texte(await outil.ainvoke(args or {}))


async def _build_agent(avec_graphique: bool):
    """Construit l'agent : démarre le serveur MCP, découvre ses tools, branche LLM + mémoire.
    Le tool local make_chart n'est ajouté que si la question demande un graphique.

    Pourquoi ne pas le garder en cache ? Streamlit appelle asyncio.run() à chaque question, donc une
    NOUVELLE boucle d'événements à chaque fois ; le client HTTP du LLM créé lors d'un appel précédent
    resterait lié à une boucle fermée (« RuntimeError: Event loop is closed »). Reconstruire l'agent
    coûte environ une seconde, la mémoire (globale) est conservée.
    """
    client = _client_mcp()
    tools_mcp = await client.get_tools()     # découverte des tools via le protocole MCP
    regle = REGLE_AVEC_GRAPHIQUE if avec_graphique else REGLE_SANS_GRAPHIQUE
    return create_agent(
        get_llm(),
        tools_mcp + ([make_chart] if avec_graphique else []),   # tools MCP (distants) + tool local
        system_prompt=SYSTEM_PROMPT.format(regle_graphique=regle),
        checkpointer=_MEMOIRE,               # mémoire de conversation
    )


def _etapes_du_dernier_tour(messages: list) -> list[dict]:
    """Extrait les étapes (appels de tools et résultats) du DERNIER tour de conversation uniquement."""
    debut = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    etapes = []
    for m in messages[debut + 1:]:
        for tc in getattr(m, "tool_calls", None) or []:
            etapes.append({"type": "appel", "tool": tc["name"], "args": tc.get("args", {})})
        if type(m).__name__ == "ToolMessage":
            etapes.append({"type": "resultat", "tool": m.name, "contenu": _texte(m.content)})
    return etapes


async def run_agent(question: str, thread_id: str = "defaut") -> tuple[str, list[dict]]:
    """Pose une question à l'agent. Retourne (réponse finale, étapes).

    `thread_id` identifie la conversation : même thread_id = même mémoire.
    """
    agent = await _build_agent(demande_un_graphique(question))
    config = {"configurable": {"thread_id": thread_id}}
    resultat = await agent.ainvoke({"messages": [("user", question)]}, config=config)
    messages = resultat["messages"]
    return str(messages[-1].content), _etapes_du_dernier_tour(messages)


# --- Version synchrone pour Streamlit (qui n'est pas asynchrone) ---
# Un seul thread d'arrière-plan fait tourner UNE boucle d'événements pour toute la durée du process :
# les clients HTTP/MCP restent ainsi toujours attachés à une boucle vivante.
_BOUCLE = None


def _boucle_arriere_plan() -> asyncio.AbstractEventLoop:
    global _BOUCLE
    if _BOUCLE is None:
        _BOUCLE = asyncio.new_event_loop()
        threading.Thread(target=_BOUCLE.run_forever, daemon=True).start()
    return _BOUCLE


def run_agent_sync(question: str, thread_id: str = "defaut") -> tuple[str, list[dict]]:
    """Équivalent bloquant de run_agent, à utiliser depuis Streamlit."""
    futur = asyncio.run_coroutine_threadsafe(run_agent(question, thread_id), _boucle_arriere_plan())
    return futur.result()


def appeler_tool_sync(nom: str, args: dict | None = None) -> str:
    """Équivalent bloquant de appeler_tool, à utiliser depuis Streamlit."""
    futur = asyncio.run_coroutine_threadsafe(appeler_tool(nom, args), _boucle_arriere_plan())
    return futur.result()
