# ♟️ Assistant d'analyse de parties d'échecs

Un assistant en langage naturel qui interroge 19 113 parties d'échecs Lichess via un **serveur MCP**, génère des graphiques Plotly
avec une **repair loop**, propose une **analyse autonome** avec **Human-in-the-Loop**, dans une interface **Streamlit**.
*(L'énoncé du projet est conservé dans `SUJET.md`.)*

## Jeu de données

- **Source :** [Kaggle datasnaek/chess](https://www.kaggle.com/datasets/datasnaek/chess) (origine : API Lichess), récupéré le 24/11/2026. Licence : CC0 : Public Domain ([texte](https://creativecommons.org/publicdomain/zero/1.0/)).
- **Taille :** 20 058 parties brutes, 19 113 après nettoyage ; 18 colonnes. Période 2013-2017.
- **Colonnes principales :** `winner`, `victory_status`, `turns`, `cadence`, `elo_moyen`, `tranche_elo`, `opening_name`, `famille_ouverture`.
- Détail et transformations : `data/SOURCE.md`. Les pseudos des joueurs sont supprimés du fichier nettoyé.

## Questions auxquelles le projet répond

| Question | Tool | Ce que montrent les données |
|---|---|---|
| 1. Quelles sont les ouvertures les plus jouées, et quels sont leurs pourcentages de victoires des Blancs, des Noirs et de nulles ? | `stats_ouvertures` | La défense sicilienne est la plus jouée (2 526 parties : Blancs 45,7 %, Noirs 49,4 %, nulles 4,9 %) |
| 2. Comment le niveau des joueurs change-t-il la durée et la fin des parties ? | `stats_par_elo` | De « 1300 ou moins » à « plus de 1900 » : 51,5 → 67,6 coups, mats 40,3 → 16,1 %, abandons 47,7 → 68,2 % |
| 3. Quelles sont la durée moyenne et la répartition des fins de partie selon la cadence ? | `stats_par_cadence` | Temps écoulé : 16,3 % en bullet contre 4,4 % en classique ; 61,7 coups en moyenne en rapide contre 45,4 en bullet |

## Architecture

```
 Streamlit (app.py)  ──question──▶  Agent ReAct (agent.py, LangGraph + mémoire MemorySaver)
   discussion · analyse guidée           │ system prompt · LLM (Ollama llama3.2)
   (Human-in-the-Loop)                   ├──▶ tools MCP  ──stdio──▶  mcp_chess_server.py (FastMCP + DuckDB)
        ▲                                │      stats_ouvertures · stats_par_elo · stats_par_cadence
        │                                │
        │                                └──▶ tool local make_chart (viz.py)
        └──── graphique Plotly ◀── LLM écrit le code Plotly ─▶ sandbox ─▶ erreur ? ─▶ repair loop (3 essais)

 Tableau de bord (dashboard.py) : tools MCP ─▶ le LLM choisit un graphique ─▶ même repair loop ─▶ cache
```

| Fichier | Rôle |
|---|---|
| `prepare_data.py` | nettoyage : `data/games.csv` → `data/games_clean.csv` |
| `mcp_chess_server.py` | serveur MCP : 3 tools (un par question), retournent des `str`, requêtes DuckDB à paramètres liés |
| `viz.py` | génération de graphique par le LLM, bac à sable, repair loop, tool local `make_chart` |
| `agent.py` | agent `create_agent` + MCP + mémoire ; `run_agent(question, thread_id) -> (réponse, étapes)` |
| `llm.py` | configuration du modèle (variables d'environnement) |
| `dashboard.py` | tableau de bord : le LLM choisit et dessine un graphique par question, résultat mis en cache |
| `app.py` | interface Streamlit (3 pages) |
| `theme.py` | thème « club d'échecs » (fond, bannière, couleurs des graphiques), avec `.streamlit/config.toml` |
| `notebook/01_exploration.ipynb` | exploration, nettoyage, test des tools, de l'agent et de la repair loop |

## Installation

Python **3.12 ou 3.13** (le 3.15 n'a pas encore de paquets précompilés pour toutes les dépendances) :

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\activate          # à refaire dans chaque nouveau terminal
python prepare_data.py          # régénère data/games_clean.csv à partir de data/games.csv (les deux sont fournis)
ollama pull llama3.2            # modèle local ; ollama serve doit tourner
```

Autre modèle ou fournisseur, sans toucher au code : variables `CHESS_MODEL`, `CHESS_BASE_URL`, `CHESS_API_KEY`
(aucune clé n'est écrite dans le dépôt).

## Lancement

```powershell
python -m streamlit run app.py
```

Trois pages, au choix dans le menu de gauche :

- **Tableau de bord :** pour chacune des 3 questions, le LLM choisit seul un graphique parmi deux, puis écrit son code.
  La première génération peut prendre plusieurs minutes, puis le résultat est relu depuis le cache
  (bouton « Régénérer » pour recommencer).
- **Discuter avec les données :** posez une question ou cliquez sur un exemple ; les tools appelés sont visibles dans
  « Étapes de l'agent ».
- **Analyse guidée :** l'agent cherche les tendances, propose 3 graphiques, vous **choisissez**, puis
  **validez / modifiez / annulez** avant la génération.

## Exemples de questions

| Question | Tool(s) attendu(s) |
|---|---|
| « Contre quelle ouverture les Noirs gagnent-ils le plus ? » | `stats_ouvertures` (`classer_par="noirs"`) |
| « Compare la fin des parties selon le niveau Elo et selon la cadence. » | `stats_par_elo` puis `stats_par_cadence` |
| « Quelles sont les tendances principales ? » | les trois tools |
| « Quel niveau de joueurs abandonne le plus ? Montre-moi un graphique. » | `stats_par_elo` puis `make_chart` |
| « Capitale de la France ? » | aucun (refus poli, hors sujet) |

## Limites connues

- **Modèle local de 3 milliards de paramètres.** Lors des tests du 30/11/2026, `llama3.2` a le plus souvent choisi les bons tools, mais a **souvent mal
  lu les résultats**. Fiez-vous aux chiffres affichés sous la réponse. Un autre modèle peut être branché via `CHESS_MODEL`.
- **Graphiques :** les nombres de parties et les moyennes par groupe sont généralement réussis. Les **pourcentages par groupe** et les graphiques à
  **plusieurs séries** échouent, ou s'affichent avec des chiffres faux ; donner plus de détails dans la demande ou autoriser 6 essais n'a rien changé.
  Le menu de l'analyse guidée signale ces demandes par ⚠️.
- **Tableau de bord :** quand il formulait librement ses demandes, le modèle proposait des graphiques hors sujet ou impossibles à programmer. Il
  choisit donc dans une liste limitée aux nombres et aux moyennes ; un contrôle écarte les graphiques vides ou illisibles, sans garantir que les
  valeurs sont justes.
- **Garde-fous :** `make_chart` n'est proposé que si la question réclame un graphique (mots comme « graphique », « courbe », « barres ») ; la longueur
  des réponses est plafonnée ; les exemples des prompts portent sur d'autres sujets que les trois questions.
- **La repair loop ne détecte que les plantages**, pas un graphique faux qui s'exécute.
- **Cadences :** classées sur le temps de base seul (bullet ≤ 2 min, blitz ≤ 5, rapide ≤ 15, classique au-delà). Lichess tient aussi compte de
  l'incrément. Le bullet ne compte que 123 parties.
- **Noms d'ouvertures :** la famille est le texte avant `:`, `|` ou `#`. Le jeu de données distingue par exemple « Queen's Pawn », « Queen's Pawn Game »
  et « Queen's Pawn Opening », qui restent donc séparées.
- **Taux par ouverture :** les classements par pourcentage ne gardent que les ouvertures jouées au moins 100 fois.
- **Biais du jeu :** parties de certaines équipes Lichess, période 2013-2017, Elo plutôt moyen ; non représentatif de tous les joueurs.
