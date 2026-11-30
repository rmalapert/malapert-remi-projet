"""
Configuration du LLM — un seul endroit pour changer de modèle.

Comme dans le cours (séance 10), on utilise Ollama en local via son API compatible OpenAI.
Pour utiliser un autre modèle ou un autre fournisseur, il suffit de définir des variables
d'environnement, sans toucher au code :
    CHESS_MODEL     (défaut : llama3.2)
    CHESS_BASE_URL  (défaut : http://localhost:11434/v1)
    CHESS_API_KEY   (défaut : ollama — Ollama ignore la valeur ; ne JAMAIS écrire une vraie clé dans le code)
"""
import os

from langchain_openai import ChatOpenAI

# Longueur maximale d'une réponse du modèle (en tokens). Sans cette limite, un petit modèle peut se mettre
# à répéter du texte sans jamais s'arrêter. Nos réponses et nos codes Plotly sont bien plus courts.
MAX_TOKENS = 800


def get_llm(temperature: float = 0) -> ChatOpenAI:
    # temperature=0 : réponses les plus déterministes possibles (important pour générer du code)
    return ChatOpenAI(
        model=os.environ.get("CHESS_MODEL", "llama3.2"),
        base_url=os.environ.get("CHESS_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.environ.get("CHESS_API_KEY", "ollama"),
        temperature=temperature,
        # `extra_body` envoie le champ tel quel : `max_tokens` est le nom compris par l'API d'Ollama
        extra_body={"max_tokens": MAX_TOKENS},
    )
