"""
Entraîneur IA — configuration centrale.
==================================================
Un seul endroit pour tous les chemins, valeurs par défaut et réglages.
core.py et desktop_app.py importent d'ici (avec repli si absent).

Ne supprime pas ce fichier : c'est la fondation de l'Étape 1.
"""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
# Dossiers (relatifs au dossier de l'app)
# ---------------------------------------------------------------------------
# APP_DIR = dossier contenant ce fichier (app/)
# ROOT_DIR = dossier parent (racine du projet, à côté de l'exe)
if getattr(sys, "frozen", False):
    # Bundle .exe (PyInstaller onefile) : sys.executable = EntraineurIA.exe
    ROOT_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:
    # En développement : __file__ = .../app/config.py -> ROOT_DIR = dossier parent
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

APP_DIR = os.path.join(ROOT_DIR, "app")

LIBRARY_DIR = os.path.join(ROOT_DIR, "mes-ia")
MERGED_DIR = os.path.join(ROOT_DIR, "merged-models")
GGUF_OUTPUT_DIR = os.path.join(ROOT_DIR, "gguf-export")
DATA_DIR = os.path.join(ROOT_DIR, "data")
LLAMA_CPP_DIR = os.path.join(ROOT_DIR, "llama.cpp")
CHECKPOINTS_DIR = os.path.join(ROOT_DIR, "qwen-lora-checkpoints")
PROJECTS_FILE = os.path.join(ROOT_DIR, "projets.json")  # instances d'IA (datasets séparés)

for _d in (LIBRARY_DIR, MERGED_DIR, GGUF_OUTPUT_DIR, DATA_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# Valeurs par défaut
# ---------------------------------------------------------------------------
DEFAULT_BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_VISION_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
# Gemma 4 (Google) — modèles multimodaux natifs (texte + image)
# Ces modèles n'ont PAS de variante "texte seul" : ils doivent TOUJOURS être
# chargés avec is_vision=True. "E2B" ≈ 5B paramètres réels, "E4B" ≈ 8B réels.
GEMMA4_MODEL_ID_SMALL = "google/gemma-4-E2B-it"
GEMMA4_MODEL_ID_MEDIUM = "google/gemma-4-E4B-it"
DEFAULT_ADAPTER_PATH = os.path.join(APP_DIR, "qwen3-4b-custom-adapter")
DEFAULT_DATASET_PATH = os.path.join(DATA_DIR, "mes_conversations.jsonl")

DEFAULT_SYSTEM_PROMPT = (
    "Tu es une IA en cours de personnalisation. Les échanges de cette "
    "conversation pourront être sauvegardés et utilisés comme exemples "
    "d'entraînement (fine-tuning LoRA) pour toi-même : le but est que tu "
    "apprennes, à partir de ces exemples, à répondre de façon plus adaptée "
    "et cohérente à l'avenir. Réponds donc avec le plus grand soin : sois "
    "clair, précis, dans un style que tu voudrais reproduire plus tard, "
    "car chaque bonne réponse ici pourra devenir un exemple que tu "
    "réutiliseras pour apprendre."
)

DEFAULT_AI_NAME = ""
DEFAULT_AI_CREATOR = ""

# ---------------------------------------------------------------------------
# Réglages de génération (nouveau : réglables depuis l'interface, Étape 3)
# ---------------------------------------------------------------------------
DEFAULT_GEN_PARAMS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "max_new_tokens": 512,   # avant : 256 en dur → un peu court, on passe à 512
    "do_sample": True,
}

# ---------------------------------------------------------------------------
# Choix spéciaux des listes déroulantes
# ---------------------------------------------------------------------------
NO_PARENT_CHOICE = "(aucune – nouvelle IA depuis le modèle de base)"
NO_LIBRARY_CHOICE = "— (utiliser le chemin manuel ci-dessous) —"

# ---------------------------------------------------------------------------
# Thème "Clair moderne" (choisi pour la refonte Desktop, Étape 2)
# Style épuré type LM Studio / ChatGPT : fond clair, cartes blanches,
# accent turquoise.
# ---------------------------------------------------------------------------
THEME_LIGHT = {
    "bg": "#F4F6F9",          # fond fenêtre
    "sidebar": "#FFFFFF",      # barre latérale blanche
    "panel": "#FFFFFF",        # panneaux
    "card": "#FFFFFF",         # cartes
    "card_alt": "#EEF2F6",     # cartes secondaires / zones de texte
    "border": "#DDE4EC",       # bordures douces
    "text": "#1A2332",         # texte principal
    "muted": "#6B7A90",        # texte secondaire
    "accent": "#0EA5A0",       # turquoise (un peu assombri pour fond clair)
    "accent_hover": "#14C8C0",
    "accent_text": "#FFFFFF",
    "danger": "#DC5A5A",
    "danger_hover": "#E57373",
    "nav_active": "#E6F6F4",   # fond du bouton nav sélectionné
    "nav_active_text": "#0B7C78",
    "success": "#1F9D63",
    "warning": "#C98A1B",
    "user_bubble": "#0EA5A0",  # bulle utilisateur
    "user_text": "#FFFFFF",
    "ia_bubble": "#EAF0F6",    # bulle IA
    "ia_text": "#1A2332",
}

# Conservé pour bascule éventuelle plus tard (non utilisé pour l'instant)
THEME_DARK = {
    "bg": "#0B0D10",
    "sidebar": "#12161C",
    "panel": "#161B22",
    "card": "#1C232D",
    "card_alt": "#161B22",
    "border": "#2A3340",
    "text": "#E8EEF5",
    "muted": "#8B98A8",
    "accent": "#3DB8A0",
    "accent_hover": "#4FD0B6",
    "accent_text": "#06120F",
    "danger": "#C45C5C",
    "danger_hover": "#D66E6E",
    "nav_active": "#1E2A33",
    "nav_active_text": "#3DB8A0",
    "success": "#3DB8A0",
    "warning": "#D9A441",
    "user_bubble": "#3DB8A0",
    "user_text": "#06120F",
    "ia_bubble": "#232C38",
    "ia_text": "#E8EEF5",
}

ACTIVE_THEME = THEME_LIGHT
