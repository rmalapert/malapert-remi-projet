"""
Apparence « club d'échecs » de l'application : tons mats bois et ivoire.

Les couleurs générales sont dans .streamlit/config.toml. Ce module ajoute ce que la configuration ne
permet pas : l'échiquier en fond, la bannière de pièces et l'habillage des graphiques Plotly.
Rien ici ne touche aux données ni au LLM.
"""
import plotly.graph_objects as go
import streamlit as st

IVOIRE = "#ece3d0"        # texte
BOIS_CLAIR = "#d9b98c"    # case claire
PANNEAU = "#252119"       # fond des cartes, opaque pour que le texte reste lisible sur l'échiquier
BORDURE = "#40382c"
GRILLE = "rgba(236, 227, 208, 0.12)"

# Couleurs des séries d'un graphique : bois, vert tapis, brique, ardoise, or, prune
PALETTE = ["#d9b98c", "#7f9f7a", "#b8705c", "#8a9db3", "#c8a13a", "#a487a8"]

CSS = f"""
<style>
/* Échiquier très discret en fond */
[data-testid="stAppViewContainer"] {{
    background-color: #1a1713;
    background-image: repeating-conic-gradient(rgba(217, 185, 140, 0.045) 0% 25%, transparent 0% 50%);
    background-size: 128px 128px;
    background-attachment: fixed;
}}
/* Grand cavalier en filigrane */
[data-testid="stAppViewContainer"]::after {{
    content: "♞";
    position: fixed; right: 1vw; bottom: -6vh;
    font-size: 48vh; line-height: 1; color: rgba(217, 185, 140, 0.06);
    pointer-events: none;
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stBottom"] > div {{ background: #1a1713; }}

/* Cartes, indicateurs, volets et messages : fonds mats et opaques */
[class*="st-key-panneau"], [data-testid="stMetric"], [data-testid="stChatMessage"], [data-testid="stExpander"] details {{
    background: {PANNEAU};
    border-radius: 6px;
}}
[data-testid="stMetric"] {{ border-top: 3px solid {BOIS_CLAIR}; }}
[data-testid="stMetricValue"] {{ font-family: Georgia, serif; color: {BOIS_CLAIR}; }}

/* Barre latérale : liseré en damier */
[data-testid="stSidebar"] {{ border-right: 1px solid {BORDURE}; }}

/* Bannière en haut de chaque page */
.banniere {{
    background: linear-gradient(135deg, #2b251c, #1f1b15);
    border: 1px solid {BORDURE}; border-radius: 6px; overflow: hidden; text-align: center;
}}
.banniere .pieces {{ font-size: 1.7rem; letter-spacing: 0.55rem; color: {BOIS_CLAIR}; padding-top: 0.8rem; }}
.banniere .titre {{ font-family: Georgia, serif; font-size: 2rem; font-weight: 700; color: {IVOIRE}; }}
.banniere .sous-titre {{ font-size: 0.85rem; color: #a99c85; padding-bottom: 0.8rem; }}
.banniere .damier {{
    height: 12px;
    background: repeating-conic-gradient({BOIS_CLAIR} 0% 25%, #6e5137 0% 50%) 0 0 / 24px 24px;
    opacity: 0.8;
}}
</style>
"""


def appliquer():
    """À appeler une fois par exécution : injecte la feuille de style."""
    st.html(CSS)


def banniere(titre: str):
    st.html(
        '<div class="banniere">'
        '<div class="pieces">♜♞♝♛♚♝♞♜</div>'
        f'<div class="titre">{titre}</div>'
        "<div class=\"sous-titre\">Assistant d'analyse de parties d'échecs · Lichess</div>"
        '<div class="damier"></div></div>'
    )


def habiller(figure: go.Figure) -> go.Figure:
    """Copie d'un graphique aux couleurs du thème. Seule l'apparence change, jamais les valeurs."""
    fig = go.Figure(figure)   # copie : on ne modifie pas l'original
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color=IVOIRE, title_font_family="Georgia, serif", colorway=PALETTE,
    )
    fig.update_xaxes(showgrid=False, zerolinecolor=GRILLE)   # seules les lignes horizontales aident à lire
    fig.update_yaxes(gridcolor=GRILLE, zerolinecolor=GRILLE)
    # Plotly Express fixe la couleur de chaque série à la création : on la remplace, série par série
    for i, trace in enumerate(fig.data):
        couleur = PALETTE[i % len(PALETTE)]
        if trace.type in ("bar", "histogram", "scatter", "box"):
            # on respecte un dégradé (une couleur par point) s'il y en a un
            if trace.marker.color is None or isinstance(trace.marker.color, str):
                trace.marker.color = couleur
        if trace.type in ("scatter", "box"):
            trace.line.color = couleur
    return fig
