"""
Étape 3 — Génération de graphiques par le LLM, avec REPAIR LOOP (séance 8).

Principe (vu en cours) :
  1. On résume le jeu de données et on demande au LLM d'écrire du code Plotly.
  2. On EXÉCUTE ce code dans un « bac à sable » (sandbox) : ni `import` ni `open`, seulement pandas,
     plotly et `df`. Protection PARTIELLE : pandas peut encore lire et écrire des fichiers.
  3. Si le code plante, on réinjecte le message d'erreur dans l'historique de la conversation
     et on redemande une version corrigée (REPAIR LOOP). On s'arrête après MAX_ESSAIS tentatives.

Ce module contient aussi `make_chart`, un tool LOCAL (@tool LangChain) utilisable par l'agent.
Différence avec un tool MCP : un tool local s'exécute dans le même processus que l'agent ;
un tool MCP s'exécute dans le serveur MCP (processus séparé, joint par stdio).
"""
import os
import re
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.tools import tool

from llm import get_llm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "games_clean.csv")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
DERNIER_GRAPHIQUE_JSON = os.path.join(ASSETS_DIR, "dernier_graphique.json")  # lu par Streamlit

# Nombre maximal de tentatives (le prof : « en général 3 ou 4 »)
MAX_ESSAIS = 3

# Longueur maximale d'un message d'erreur renvoyé au LLM. Certaines erreurs Plotly font des milliers de
# caractères (liste de toutes les propriétés valides) et rempliraient la mémoire du modèle (4 096 tokens).
MAX_CARACTERES_ERREUR = 500

# Fonctions Python autorisées dans le bac à sable (aucune n'ouvre de fichier ; pandas, lui, le peut)
BUILTINS_AUTORISES = {
    name: __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
    for name in [
        "len", "range", "min", "max", "sum", "round", "sorted", "list", "dict", "set", "tuple",
        "str", "int", "float", "bool", "enumerate", "zip", "abs", "print", "isinstance", "reversed",
    ]
}


def charger_donnees() -> pd.DataFrame:
    return pd.read_csv(CSV_PATH)


def resume_donnees(df: pd.DataFrame) -> str:
    """Résumé compact du DataFrame donné au LLM : colonnes, types, valeurs possibles, exemples.
    (Le LLM ne voit jamais les 19 000 lignes : sa fenêtre de contexte est limitée.)"""
    lignes = [f"DataFrame `df` : {len(df)} lignes. Colonnes :"]
    for col in df.columns:
        if df[col].dtype == object or df[col].nunique() <= 6:
            exemples = ", ".join(map(str, df[col].dropna().unique()[:6]))
            lignes.append(f"- {col} ({df[col].dtype}) valeurs possibles, ex : {exemples}")
        else:
            lignes.append(f"- {col} ({df[col].dtype}) de {df[col].min()} à {df[col].max()}")
    return "\n".join(lignes)


SYSTEM_PROMPT_CODE = """Tu es un expert Plotly. Tu écris du code Python qui construit UN graphique.
Règles strictes :
- Le DataFrame pandas s'appelle `df`. Les modules `pd`, `px` (plotly.express) et `go` sont DÉJÀ importés : n'écris AUCUN import.
- Utilise UNIQUEMENT les colonnes décrites ci-dessous, avec leur nom exact.
- Prépare les données avec pandas (groupby, value_counts...) puis construis la figure.
- La figure finale DOIT s'appeler `fig`. N'appelle PAS fig.show().
- Mets un titre en français et des libellés d'axes en français.
- Réponds avec UN SEUL bloc de code ```python ... ``` et rien d'autre.
- Garde le graphique SIMPLE (un seul type : barres, courbe, histogramme ou nuage de points).
- Pour le niveau des joueurs, utilise la colonne `tranche_elo` (déjà découpée), pas `elo_moyen`.
- `victory_status` (fin de partie) vaut 'mate', 'resign', 'outoftime' ou 'draw'.
- AGRÈGE toujours les données avec pandas (groupby, value_counts) avant de tracer : ne trace jamais `df` brut,
  sauf pour un histogramme ou un boxplot. « Les N plus joués » = `.head(N)`.
- Pour les ouvertures, utilise `famille_ouverture` (regroupée) plutôt que `opening_name` (trop détaillé).

Sens des colonnes (important) :
- `winner` vaut 'white' (Blancs gagnent), 'black' (Noirs gagnent) ou 'draw' (nulle).
- Un pourcentage « dans un groupe » = pourcentage des lignes DE CE GROUPE qui ont la valeur cherchée
  (jamais la moyenne d'une autre colonne).

Les exemples suivants montrent des TECHNIQUES sur d'autres sujets : ne les recopie pas, choisis les
colonnes d'après la demande.

Technique 1 : compter les lignes par groupe (courbe)
```python
nb = df.groupby('annee').size().reset_index(name='nb_parties')
fig = px.line(nb, x='annee', y='nb_parties', markers=True, title='Nombre de parties par année',
              labels={{'annee': 'Année', 'nb_parties': 'Nombre de parties'}})
```

Technique 2 : dans chaque groupe, pourcentage des lignes qui ont UNE valeur précise d'une colonne (barres)
```python
condition = df['increment_code'] == '10+0'          # Vrai ou Faux pour chaque ligne
part = (condition.groupby(df['annee']).mean() * 100).reset_index(name='pourcentage')
fig = px.bar(part, x='annee', y='pourcentage', title='Part des parties jouées en 10+0 par année',
             labels={{'annee': 'Année', 'pourcentage': 'Parties en 10+0 (%)'}})
```

Technique 3 : répartition en % d'une colonne selon une autre (barres groupées)
```python
pct = (pd.crosstab(df['rated'], df['winner'], normalize='index') * 100).reset_index()
long = pct.melt(id_vars='rated', var_name='resultat', value_name='pourcentage')
fig = px.bar(long, x='rated', y='pourcentage', color='resultat', barmode='group',
             title='Résultats des parties classées et non classées',
             labels={{'rated': 'Partie classée', 'pourcentage': 'Parties (%)', 'resultat': 'Résultat'}})
```

Technique 4 : les N valeurs les plus fréquentes (barres)
```python
top = df['increment_code'].value_counts().head(3).reset_index()
top.columns = ['code', 'nb_parties']
fig = px.bar(top, x='code', y='nb_parties', title='Les 3 réglages de pendule les plus fréquents',
             labels={{'code': 'Réglage', 'nb_parties': 'Nombre de parties'}})
```

{resume}
"""


def extraire_code(texte: str) -> str:
    """Récupère le code dans le bloc ```python ... ``` de la réponse du LLM."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", texte, re.DOTALL)
    code = m.group(1) if m else texte
    # Le LLM met souvent des imports malgré la consigne : ils sont inutiles (modules déjà fournis)
    # et interdits dans le bac à sable, on les retire.
    code = "\n".join(l for l in code.splitlines() if not re.match(r"\s*(import |from \S+ import )", l))
    # Même chose pour fig.show() : il ouvrirait un navigateur. L'affichage est géré par l'application.
    code = "\n".join(l for l in code.splitlines() if ".show(" not in l)
    return code.strip()


def executer_code(code: str, df: pd.DataFrame) -> go.Figure:
    """Exécute le code dans le bac à sable et retourne la figure `fig`. Lève une exception sinon."""
    espace = {"__builtins__": BUILTINS_AUTORISES, "df": df.copy(), "pd": pd, "px": px, "go": go}
    exec(code, espace)  # noqa: S102 — exécution volontaire, mais dans un espace restreint
    fig = espace.get("fig")
    if not isinstance(fig, go.Figure):
        raise ValueError("Le code ne définit pas de variable `fig` de type Figure Plotly.")
    return fig


def generer_graphique(demande: str, llm=None, max_essais: int = MAX_ESSAIS) -> dict:
    """Pipeline complet avec repair loop. Retourne un dict :
    {"ok": bool, "fig": Figure|None, "code": str, "essais": int, "erreurs": [str, ...]}"""
    llm = llm or get_llm()
    df = charger_donnees()

    # L'historique de la conversation avec le LLM : c'est lui qui sert de « mémoire » à la boucle
    historique = [
        SystemMessage(content=SYSTEM_PROMPT_CODE.format(resume=resume_donnees(df))),
        HumanMessage(content=f"Graphique demandé : {demande}"),
    ]
    erreurs, code = [], ""
    for essai in range(1, max_essais + 1):
        reponse = llm.invoke(historique).content
        code = extraire_code(reponse)
        try:
            fig = executer_code(code, df)
            return {"ok": True, "fig": fig, "code": code, "essais": essai, "erreurs": erreurs}
        except Exception as e:
            # Le début du message suffit : il contient le type d'erreur et sa cause
            message = f"{type(e).__name__}: {e}"[:MAX_CARACTERES_ERREUR]
            erreurs.append(message)
            # REPAIR : on réinjecte la réponse fautive puis l'erreur, et on redemande une correction
            historique.append(AIMessage(content=reponse))
            historique.append(HumanMessage(content=(
                f"Ton code a produit cette erreur :\n{message}\n"
                "Corrige-le. Rappel : pas d'import, la figure s'appelle `fig`, "
                "utilise uniquement les colonnes décrites. Réponds avec un seul bloc ```python```."
            )))
    return {"ok": False, "fig": None, "code": code, "essais": max_essais, "erreurs": erreurs}


def sauvegarder(fig: go.Figure, nom: str = "graphique") -> str:
    """Enregistre la figure en HTML (assets/) et en JSON (pour que Streamlit puisse l'afficher)."""
    os.makedirs(ASSETS_DIR, exist_ok=True)
    chemin_html = os.path.join(ASSETS_DIR, f"{nom}_{int(time.time())}.html")
    fig.write_html(chemin_html)
    with open(DERNIER_GRAPHIQUE_JSON, "w", encoding="utf-8") as f:
        f.write(pio.to_json(fig))
    return chemin_html


@tool
def make_chart(demande: str) -> str:
    """Génère un graphique Plotly. `demande` est une phrase en français qui précise le type de graphique,
    ce qu'on met en abscisse et ce qu'on mesure en ordonnée. À appeler APRÈS avoir obtenu les chiffres
    avec les outils d'analyse. Retourne le résultat de la génération et le chemin du fichier HTML."""
    res = generer_graphique(demande)
    if not res["ok"]:
        return (f"Échec : impossible de générer le graphique après {res['essais']} essais. "
                f"Dernière erreur : {res['erreurs'][-1]}")
    chemin = sauvegarder(res["fig"])
    titre = res["fig"].layout.title.text or "(sans titre)"
    return (f"Graphique '{titre}' généré en {res['essais']} essai(s) et enregistré dans {chemin}.\n"
            f"Valeurs réellement tracées : {valeurs_tracees(res['fig'])}\n"
            "Interprète UNIQUEMENT à partir de ces valeurs.")


def valeurs_tracees(fig: go.Figure, max_points: int = 12) -> str:
    """Résume les valeurs (x -> y) du graphique, pour que l'agent interprète de vrais chiffres
    et non ce qu'il imagine voir. (Données structurées, comme conseillé en cours.)"""
    morceaux = []
    for trace in fig.data[:3]:
        x = getattr(trace, "x", None)
        y = getattr(trace, "y", None)
        if x is None or y is None:
            continue
        paires = [f"{a} -> {round(float(b), 1)}" for a, b in list(zip(x, y))[:max_points]
                  if isinstance(b, (int, float)) or str(b).replace('.', '', 1).isdigit()]
        if paires:
            morceaux.append("; ".join(paires))
    return " | ".join(morceaux) if morceaux else "(non lisibles)"
