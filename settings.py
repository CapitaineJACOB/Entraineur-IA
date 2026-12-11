"""
Entraîneur IA — Paramètres utilisateur persistants (JSON).
==========================================================
Gère thème, langue, notifications, modèle préféré et géométrie de fenêtre.
Aucune dépendance lourde : importable partout.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Fichier de config utilisateur à côté de l'exe / du script (dossier racine)
if getattr(sys, "frozen", False):
    SETTINGS_DIR = Path(os.path.dirname(sys.executable))
else:
    # En développement : __file__ = .../app/settings.py -> SETTINGS_DIR = dossier parent
    SETTINGS_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SETTINGS_FILE = SETTINGS_DIR / "user_settings.json"

DEFAULT_SETTINGS = {
    "theme": "light",             # "light" | "dark"
    "language": "fr",             # "fr" | "en"
    "tutorial_seen": False,       # guide affiché au premier démarrage
    "export_notification": True,  # notifier quand export fini
    "preferred_model": "",        # ID du modèle préféré, pré-remplit l'app
    "window_geometry": "",        # ex : "1320x860+40+40"
}

_settings_cache: dict | None = None


def load_settings() -> dict:
    global _settings_cache
    if _settings_cache is not None:
        return _settings_cache
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            # fusion avec défauts (au cas où nouvelles clés)
            merged = DEFAULT_SETTINGS.copy()
            merged.update(data)
            _settings_cache = merged
            return merged
        except Exception:
            pass
    _settings_cache = DEFAULT_SETTINGS.copy()
    return _settings_cache


def _hide_settings_file() -> None:
    """Masque user_settings.json dans l'Explorateur Windows."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.kernel32.SetFileAttributesW(str(SETTINGS_FILE), 0x02)
    except Exception:
        pass


def save_settings(settings: dict) -> bool:
    global _settings_cache
    try:
        merged = DEFAULT_SETTINGS.copy()
        merged.update(settings)
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)
        _settings_cache = merged
        _hide_settings_file()
        return True
    except Exception:
        return False


def get_setting(key: str, default=None):
    return load_settings().get(key, default)


def set_setting(key: str, value):
    s = load_settings()
    s[key] = value
    save_settings(s)


# ---------------------------------------------------------------------------
# Textes UI (FR/EN)
# ---------------------------------------------------------------------------
_FR = {
    # Général
    "app_title": "Entraîneur IA",
    "app_tagline": "Studio IA local",
    "section_workspace": "Espace de travail",
    "section_resources": "Ressources",
    "project_active": "PROJET ACTIF",
    "project_none": "Aucune IA",
    "btn_refresh": "↻ Actualiser",
    "btn_browse": "Parcourir…",
    "btn_cancel": "Annuler",
    "btn_create": "Créer",
    "btn_save": "💾 Enregistrer",
    "btn_delete": "Supprimer",
    "btn_open": "Ouvrir",
    "btn_chat": "💬 Chat",
    "btn_copy": "Copier",
    "btn_close": "Fermer",
    "no_parent_choice": "(aucune – nouvelle IA depuis le modèle de base)",
    "no_library_choice": "— (utiliser le chemin manuel ci-dessous) —",
    "toast_theme": "Thème appliqué ✅",
    "toast_language": "Langue appliquée ✅",

    # Navigation
    "nav_home": "🏠  Accueil",
    "nav_chat": "💬  Chat",
    "nav_dataset": "📊  Dataset",
    "nav_train": "🎓  Entraînement",
    "nav_library": "📚  Bibliothèque",
    "nav_modele": "⚙️  Modèle",
    "nav_export": "📦  Export GGUF",
    "settings_title": "⚙️  Paramètres",

    # Accueil
    "home_title": "Accueil",
    "home_subtitle": "Bienvenue ! Nomme ton IA, discute dans Chat, sauvegarde des exemples puis lance un entraînement.",
    "home_hero_title": "Ton espace IA",
    "home_hero_sub": "Projet actif : {name}",
    "home_hero_meta": "{examples} exemples · {versions} versions",
    "home_open_chat": "💬 Ouvrir le chat",
    "home_train_btn": "🎓 Entraîner",
    "home_tutorial_title": "🚀 Démarrage rapide",
    "home_tutorial_body": "1. Dans Chat, donne un nom à ton IA et indique son créateur.\n2. Discute, puis clique sur « Sauvegarder » pour ajouter les échanges au dataset.\n3. Dans Entraînement, choisis le modèle de base et lance le LoRA.\n4. Retrouve ta version dans Bibliothèque, teste-la puis exporte-la en GGUF.",
    "home_tutorial_footer": "Application développée par Capitaine JACOB · Guide complet : TUTO_DEMARRAGE.txt",
    "home_projects_title": "Mes IA",
    "home_new_ai": "＋ Nouvelle IA",
    "home_no_projects": "Aucune IA pour l'instant — crée ta première instance avec « ＋ Nouvelle IA ».",
    "home_active_badge": "● Active",
    "home_inactive_badge": "○ Inactive",
    "home_open_project": "Ouvrir →",
    "home_delete_project": "🗑",
    "home_stats_model": "Modèle chargé",
    "home_stats_gpu": "GPU / VRAM",
    "home_stats_dataset": "Dataset",
    "home_stats_library": "Bibliothèque",
    "home_model_none": "Aucun — va dans ⚙️ Modèle",
    "home_model_value": "{engine} · {base}",
    "home_dataset_value": "{total} exemples ({chat} 💬 + {identity} 🧬)",
    "home_library_value": "{count} IA · {size} Mo",
    "home_quick_actions": "Actions rapides",
    "home_action_chat": "💬 Discuter",
    "home_action_dataset": "📊 Voir le dataset",
    "home_action_train": "🎓 Entraîner",
    "home_action_model": "⚙️ Charger un modèle",
    "home_recent_title": "Dernières versions",
    "home_recent_empty": "Aucune version pour ce projet — entraîne-la dans 🎓.",
    "home_recent_line": "• {name} — {base} · {examples} ex.",

    # Chat
    "chat_title": "Chat",
    "chat_subtitle": "Discute avec ton IA et garde les bons échanges pour l'entraîner.",
    "chat_model_none": "● aucun modèle",
    "chat_model_ready": "🟢 {name}",
    "chat_identity_title": "Identité de l'IA",
    "chat_identity_hint": "Enregistrée par projet et utilisée dans le prompt système.",
    "chat_identity_saved": "✅ Identité enregistrée.",
    "chat_clear_confirm_title": "Nouvelle conversation",
    "chat_clear_confirm": "Effacer la conversation actuelle ? Elle n'est pas sauvegardée automatiquement.",
    "chat_ai_name_label": "Nom de l'IA",
    "chat_ai_creator_label": "Créateur",
    "chat_name_ph": "ex : Mon IA",
    "chat_creator_ph": "ex : ton studio",
    "chat_gen_identity": "🧬 Générer identité",
    "chat_test_identity": "🧪 Tester identité",
    "chat_advanced_show": "⚙️ Réglages",
    "chat_advanced_hide": "⚙️ Masquer les réglages",
    "chat_system_prompt": "Prompt système",
    "chat_system_prompt_hint": "Décris le comportement et le ton de l'IA. Sauvegardé par projet.",
    "chat_temperature": "🌡 Température",
    "chat_top_p": "🎯 Top-p",
    "chat_max_tokens": "📏 Longueur max",
    "chat_tokens_value": "{n} tokens",
    "chat_empty_title": "Prêt à discuter ?",
    "chat_empty_sub": "Charge un modèle dans ⚙️ Modèle, puis écris ton premier message.",
    "chat_placeholder": "Écris ton message… (Entrée = envoyer)",
    "chat_send": "Envoyer ➤",
    "chat_image_tooltip": "Joindre une image",
    "chat_save": "💾 Sauvegarder",
    "chat_new": "🗑 Nouvelle",
    "chat_import": "📂 Importer .jsonl",
    "chat_you": "Toi",
    "chat_assistant": "✨ {name}",
    "chat_need_model_title": "Modèle",
    "chat_need_model_msg": "Charge d'abord un modèle dans ⚙️ Modèle (ou 📚 Bibliothèque).",
    "chat_generating": "✍️ Génération…",
    "chat_test_running": "🧪 Test d'identité en cours…",
    "chat_test_done": "✅ Test terminé — vérifie que le nom/créateur sont bons.",
    "chat_new_conversation": "Nouvelle conversation — à toi de jouer 💬",
    "chat_copied": "Copié ✅",
    "chat_image_prompt": "Décris cette image en détail.",
    "chat_nothing_to_save": "⚠️ Rien à sauvegarder, la conversation est vide.",
    "chat_test_q_who": "Qui es-tu ?",
    "chat_test_q_creator": "Qui t'a créé ?",
    "chat_test_q_qwen": "Es-tu Qwen ?",

    # Dataset
    "dataset_title": "Dataset",
    "dataset_subtitle": "Visualise, cherche et nettoie les exemples d'entraînement du projet.",
    "dataset_path_label": "Fichier du projet",
    "dataset_file_hint": "Dataset du projet actif — modifiable librement (JSONL).",
    "dataset_file_ph": "chemin du dataset .jsonl",
    "dataset_filter_all": "Tous",
    "dataset_filter_chat": "Chat",
    "dataset_filter_identity": "Identité",
    "filetype_all": "Tous les fichiers",
    "dataset_search_ph": "🔎 Rechercher un exemple…",
    "dataset_import": "📂 Importer .jsonl",
    "dataset_cleanup": "🧹 Anciennes identités",
    "dataset_clear": "🗑 Vider",
    "dataset_count": "{total} ex. · {chat} 💬 · {identity} 🧬",
    "dataset_empty": "Aucun exemple — discute puis 💾 Sauvegarder, ou importe un .jsonl.",
    "dataset_no_result": "Aucun exemple ne correspond à la recherche.",
    "dataset_deleted": "🗑 Exemple #{index} supprimé.",
    "dataset_delete_title": "Supprimer l'exemple",
    "dataset_delete_confirm": "Supprimer l'exemple #{index} ?",
    "dataset_clear_confirm_title": "Vider le dataset",
    "dataset_clear_confirm": "Supprimer TOUS les exemples de « {name} » ?",
    "dataset_cleared": "🗑 Dataset vidé.",
    "dataset_help": "Astuce : les exemples sauvegardés depuis le chat servent directement au fine-tuning.",
    "dataset_showing": "{shown} affichés sur {total}",

    # Entraînement
    "train_title": "Entraînement LoRA",
    "train_subtitle": "Fine-tune un modèle sur le dataset du projet, puis retrouve la version dans la Bibliothèque.",
    "train_warning": "⚠️ L'entraînement décharge le chat pour libérer la VRAM. Recharge ensuite le modèle dans Modèle ou la Bibliothèque.",
    "train_project_banner": "📁 Projet actif : {name} — la version sera rattachée à ce projet.",
    "train_section_model": "Modèle & dataset",
    "train_section_identity": "Identité de la version",
    "train_section_lora": "Paramètres LoRA",
    "train_base_label": "Modèle de base (HuggingFace ou chemin local)",
    "train_base_ph": "ex : Qwen/Qwen3-4B-Instruct-2507",
    "train_dataset_label": "Dataset d'entraînement",
    "train_dataset_hint": "Le dataset du projet actif est utilisé par défaut.",
    "train_vision": "👁 Modèle de base vision (VLM)",
    "train_vision_auto": "Détection automatique depuis le nom du modèle.",
    "train_name_label": "Nom de la version",
    "train_name_ph": "ex : MonIA_V1",
    "train_desc_label": "Description (optionnel)",
    "train_desc_ph": "ex : version plus concise",
    "train_continue_label": "🔁 Continuer depuis",
    "train_lora_r": "r",
    "train_lora_alpha": "alpha",
    "train_lora_dropout": "dropout",
    "train_lora_targets": "modules ciblés",
    "train_lora_lr": "learning rate",
    "train_lora_batch": "batch",
    "train_lora_accum": "accumulation",
    "train_lora_epochs": "époques",
    "train_lora_targets_hint": "Séparés par des virgules. Ex : q_proj,v_proj,k_proj,o_proj",
    "train_start": "🚀 Lancer l'entraînement",
    "train_stop": "🛑 Arrêter",
    "train_upgrade": "⬆️ MAJ paquets IA",
    "train_log_title": "Journal d'entraînement",
    "train_log_placeholder": "Le journal s'affichera ici pendant l'entraînement.",
    "train_starting": "🚀 Démarrage… (nettoyage de l'état chat)",
    "train_running": "Entraînement…",
    "train_name_required_title": "Nom",
    "train_name_required_msg": "Donne un nom à la version (ex : MonIA_V1).",
    "train_base_required_title": "Modèle",
    "train_base_required_msg": "Indique le modèle de base à entraîner.",
    "train_dataset_empty_title": "Dataset vide",
    "train_dataset_empty_msg": "Le dataset du projet est vide. Ajoute des exemples dans 💬 Chat ou 📊 Dataset.",
    "train_unexpected": "❌ Erreur inattendue : {err}",
    "train_upgrade_confirm_title": "MAJ paquets IA",
    "train_upgrade_confirm": "Mettre à jour transformers, accelerate, bitsandbytes, peft et trl ?\n\n"
                             "Internet requis. Il faudra fermer puis relancer l'appli après.",
    "train_upgrade_running": "⬆️ Mise à jour en cours…",

    # Bibliothèque
    "library_title": "Bibliothèque",
    "library_subtitle": "Tes IA entraînées : charge-les pour discuter, exporte-les ou supprime-les.",
    "library_search_ph": "🔎 Rechercher une IA…",
    "library_filter_all": "Toutes",
    "library_filter_project": "Projet actif",
    "library_filter_vision": "Vision",
    "library_count": "{count} IA affichée(s)",
    "library_empty": "Aucune IA — entraîne-en une dans 🎓.",
    "library_empty_filter": "Aucune IA ne correspond à ce filtre.",
    "library_load": "💬 Charger",
    "library_delete": "🗑 Supprimer",
    "library_open_folder": "📂 Dossier",
    "library_delete_title": "Supprimer",
    "library_delete_msg": "Supprimer « {name} » ?\n\nLe dossier de la version sera effacé.",
    "library_loading": "⏳ Chargement de {name}…",
    "library_load_failed": "🔴 échec",
    "library_meta": "base : {base}   ·   parent : {parent}   ·   {examples} ex.   ·   {size} Mo",
    "library_vision_badge": "👁 vision",
    "library_project_badge": "📁 {name}",
    "library_open_folder_failed": "❌ Impossible d'ouvrir le dossier.",

    # Modèle
    "modele_title": "Modèle",
    "modele_subtitle": "Charge un modèle HuggingFace 4-bit (chat + entraînement) ou un GGUF (chat léger).",
    "modele_engine_label": "Moteur",
    "modele_engine_hf": "HuggingFace (4-bit)",
    "modele_engine_gguf": "GGUF (llama.cpp)",
    "modele_vision_checkbox": "👁 Modèle avec support image (VLM)",
    "modele_hf_base_label": "Modèle de base (ID HuggingFace ou chemin local)",
    "modele_hf_base_ph": "ex : Qwen/Qwen3-4B-Instruct-2507",
    "modele_vision_detected": "👁 Modèle VISION détecté → la case se coche automatiquement.",
    "modele_text_detected": "📝 Modèle TEXTE détecté → décoche la case si tu ne veux pas d'images.",
    "modele_preset_text": "Texte : Qwen3-4B",
    "modele_preset_vision": "👁 Vision : Qwen3-VL-4B",
    "modele_preset_gemma_small": "👁 Gemma 4 (2B eff.)",
    "modele_preset_gemma_medium": "👁 Gemma 4 (4B eff.)",
    "modele_use_adapter": "Charger un adapter LoRA",
    "modele_adapter_library_label": "Adapter depuis la bibliothèque",
    "modele_adapter_path_label": "Chemin adapter LoRA (si pas de bibliothèque)",
    "modele_adapter_path_ph": "…/adapter_config.json ou dossier de l'adapter",
    "modele_load_hf": "Charger HuggingFace",
    "modele_loading_hf": "Chargement…",
    "modele_gguf_file_label": "Fichier .gguf",
    "modele_gguf_file_ph": "…/model-Q4_K_M.gguf",
    "modele_mmproj_label": "mmproj (vision)",
    "modele_mmproj_ph": "…/mmproj-model-f16.gguf (optionnel)",
    "modele_ctx_label": "Contexte (n_ctx)",
    "modele_layers_label": "Couches GPU (-1 = tout)",
    "modele_load_gguf": "Charger GGUF",
    "modele_loading_gguf": "Chargement GGUF…",
    "modele_status_title": "État du modèle",
    "modele_status_none": "Aucun modèle chargé.",
    "modele_unload": "⏏ Décharger",
    "modele_unloaded": "⏏ Modèle déchargé — VRAM libérée.",
    "modele_base_required_title": "Modèle",
    "modele_base_required_msg": "Indique un modèle de base HuggingFace ou un chemin local.",
    "modele_gguf_required_title": "GGUF",
    "modele_gguf_required_msg": "Choisis un fichier .gguf à charger.",
    "modele_unload_confirm": "Décharger le modèle et libérer la VRAM ?",
    "modele_hf_hint": "4-bit recommandé sur GTX 1080 (8 Go). L'adapter LoRA est optionnel.",
    "modele_gguf_hint": "GGUF = chat léger (pas d'entraînement). Ajoute le mmproj pour les modèles vision.",

    # Export
    "export_title": "Export GGUF",
    "export_subtitle": "Convertit une version pour LM Studio / Ollama.",
    "export_ai_label": "IA à exporter",
    "export_badge_select": "👁‍🗨 Sélectionne une IA — je vérifierai si elle est VISION ou TEXTE.",
    "source_metadata": "métadonnées",
    "source_adapter": "config de l'adapter",
    "source_unknown": "indéterminé",
    "export_badge_vision": "👁 IA VISION ({base}, via {source}) — l'export génère le modèle langage + le projecteur mmproj.",
    "export_badge_text": "📝 IA TEXTE ({base}, via {source}) — export du modèle langage uniquement.",
    "export_name_label": "Nom affiché",
    "export_name_ph": "ex : Mon IA",
    "export_desc_label": "Description (optionnel)",
    "export_desc_ph": "ex : mon IA locale",
    "export_formats_label": "Formats de quantization",
    "export_formats_hint": "Q4_K_M est le meilleur compromis taille/qualité. Coche plusieurs formats si besoin.",
    "export_mmproj_label": "mmproj vision",
    "mmproj_f16": "F16 (qualité max)",
    "mmproj_q8": "Q8_0 (léger, petites configs)",
    "mmproj_tq2": "TQ2_0 (ultra-léger, expérimental)",
    "export_start": "📦 Exporter",
    "export_stop": "🛑",
    "export_tools": "🔧 Outils vision",
    "export_log_title": "Journal d'export",
    "export_running": "📦 Export en cours…",
    "export_choose_ai_title": "Export",
    "export_choose_ai_msg": "Choisis une IA à exporter.",
    "export_no_format_title": "Formats",
    "export_no_format_msg": "Coche au moins un format de quantization.",
    "export_done_title": "Export terminé",
    "export_done_msg": "Les fichiers GGUF sont dans gguf-export.",
    "export_folder": "📂 Ouvrir le dossier d'export",

    # Tutoriel
    "tutorial_window_title": "Tutoriel",
    "tutorial_first_badge": "PREMIER DÉMARRAGE",
    "tutorial_replay_badge": "GUIDE INTERACTIF",
    "tutorial_step_counter": "Étape {current} sur {total}",
    "tutorial_skip": "Passer le tutoriel",
    "tutorial_close": "Fermer",
    "tutorial_back": "← Précédent",
    "tutorial_next": "Suivant →",
    "tutorial_finish": "C'est parti !",
    "tutorial_sidebar": "❓  Tutoriel",
    "tutorial_reopen": "Revoir le tutoriel",
    "tutorial_welcome_short": "Bienvenue",
    "tutorial_ready_short": "C'est parti",
    "tutorial_s0_title": "Bienvenue dans Entraîneur IA",
    "tutorial_s0_body": "Crée, entraîne et exporte tes propres IA locales, sans service en ligne.\n\nCe guide te présente chaque section en quelques secondes. Tu pourras le rouvrir depuis les Paramètres.",
    "tutorial_s1_title": "Accueil — ton tableau de bord",
    "tutorial_s1_body": "Retrouve ton projet actif, le nombre d'exemples, les versions entraînées, l'état du GPU et les actions rapides.\n\n💡 « Nouvelle IA » crée un projet séparé avec son propre dataset.",
    "tutorial_s2_title": "Chat — discute et prépare les exemples",
    "tutorial_s2_body": "Donne un nom à ton IA, indique son créateur et discute avec elle.\n\n💡 Clique sur « Sauvegarder » pour ajouter les échanges au dataset. Les réglages ajustent la créativité et la longueur des réponses.",
    "tutorial_s3_title": "Dataset — la matière première",
    "tutorial_s3_body": "Tous les exemples du projet actif sont ici : recherche, filtres, import .jsonl, suppression et génération d'identité.\n\n💡 Un dataset varié et propre donne une IA plus cohérente.",
    "tutorial_s4_title": "Entraînement — personnalise ton IA",
    "tutorial_s4_body": "Choisis le modèle de base, vérifie les paramètres LoRA et lance l'entraînement. Le journal affiche la progression.\n\n💡 Une carte NVIDIA est recommandée. Le CPU fonctionne, mais reste beaucoup plus lent.",
    "tutorial_s5_title": "Bibliothèque — tes versions entraînées",
    "tutorial_s5_body": "Chaque entraînement crée une version de ton IA. Charge-la pour discuter, compare les versions ou supprime celles dont tu n'as plus besoin.\n\n💡 Tu peux aussi continuer un entraînement depuis une version existante.",
    "tutorial_s6_title": "Modèle — le moteur de l'IA",
    "tutorial_s6_body": "Charge un modèle HuggingFace, une version entraînée ou un fichier GGUF. C'est lui qui génère les réponses dans le chat.\n\n💡 Commence par un petit modèle adapté à la VRAM de ta carte graphique.",
    "tutorial_s7_title": "Export GGUF — utilise ton IA ailleurs",
    "tutorial_s7_body": "Transforme une version entraînée en fichier GGUF pour LM Studio, llama.cpp ou un autre logiciel.\n\n💡 Le format Q4_K_M offre le meilleur compromis entre taille et qualité.",
    "tutorial_s8_title": "Paramètres — adapte l'application",
    "tutorial_s8_body": "Change le thème clair/sombre, la langue FR/EN, les notifications et le modèle préféré. Tu peux aussi ouvrir les dossiers de données.\n\n💡 « Revoir le tutoriel » rouvre cette fenêtre à tout moment.",
    "tutorial_s9_title": "Tout est prêt !",
    "tutorial_s9_body": "Crée ton premier projet, discute avec ton IA et sauvegarde quelques bons exemples.\n\nLe guide complet se trouve dans TUTO_DEMARRAGE.txt. Bon entraînement !\n\nApplication développée par Capitaine JACOB.",
    "settings_tutorial_title": "Aide & tutoriel",
    "settings_tutorial_text": "Relance le guide interactif pour revoir chaque section de l'application.",

    # Paramètres
    "settings_subtitle": "Apparence, langue, notifications et modèle préféré.",
    "settings_appearance": "Apparence",
    "settings_theme": "Thème",
    "settings_theme_light": "Clair",
    "settings_theme_dark": "Sombre",
    "settings_theme_hint": "Le thème s'applique immédiatement, sans redémarrer.",
    "settings_language": "Langue",
    "settings_lang_fr": "Français",
    "settings_lang_en": "English",
    "settings_language_hint": "L'interface se recharge dans la langue choisie.",
    "settings_notifications": "Notifications",
    "settings_notify_export": "Notifier quand l'export est terminé",
    "settings_notify_hint": "Une fenêtre s'ouvre quand un export GGUF est terminé.",
    "settings_preferred_model": "Modèle d'IA préféré",
    "settings_preferred_model_hint": "Pré-remplit les champs « modèle de base » (Modèle + Entraînement).",
    "settings_preferred_model_ph": "ID HuggingFace (vide = défaut Qwen)",
    "settings_saved": "✅ Enregistré — sera pré-rempli au prochain lancement",
    "settings_about": "À propos",
    "settings_about_text": "Entraîneur IA · entraînement LoRA local + export GGUF.\n"
                           "Tes données restent sur ta machine.",
    "settings_open_data": "📂 Données",
    "settings_open_library": "📂 Bibliothèque",
    "settings_open_exports": "📂 Exports",
    "settings_version_line": "Entraîneur IA · v{version} · Paramètres : user_settings.json",

    # Dialogue nouvelle IA
    "new_ai_title": "Nouvelle IA",
    "new_ai_subtitle": "Elle aura son dataset vide, son identité et son prompt système à elle.",
    "new_ai_name_label": "Nom de l'IA",
    "new_ai_name_ph": "ex : Nova",
    "new_ai_creator_label": "Créateur (optionnel)",
    "new_ai_creator_ph": "ex : ton studio",
    "new_ai_name_required": "⚠️ Donne au moins un nom.",
    "new_ai_error": "❌ Impossible de créer l'IA (dossier inaccessible ?).",
    "delete_project_title": "Supprimer",
    "delete_project_msg": "Supprimer le projet « {name} » ?\n\nSon dataset sera supprimé. "
                          "Les versions entraînées restent dans la bibliothèque.",
    "delete_project_last_title": "Supprimer",
    "delete_project_last_msg": "Impossible de supprimer la dernière IA : il en faut au moins une.",
}

_EN = {
    # General
    "app_title": "Entraîneur IA",
    "app_tagline": "Local AI studio",
    "section_workspace": "Workspace",
    "section_resources": "Resources",
    "project_active": "ACTIVE PROJECT",
    "project_none": "No AI yet",
    "btn_refresh": "↻ Refresh",
    "btn_browse": "Browse…",
    "btn_cancel": "Cancel",
    "btn_create": "Create",
    "btn_save": "💾 Save",
    "btn_delete": "Delete",
    "btn_open": "Open",
    "btn_chat": "💬 Chat",
    "btn_copy": "Copy",
    "btn_close": "Close",
    "no_parent_choice": "(none – new AI from the base model)",
    "no_library_choice": "— (use the manual path below) —",
    "toast_theme": "Theme applied ✅",
    "toast_language": "Language applied ✅",

    # Navigation
    "nav_home": "🏠  Home",
    "nav_chat": "💬  Chat",
    "nav_dataset": "📊  Dataset",
    "nav_train": "🎓  Training",
    "nav_library": "📚  Library",
    "nav_modele": "⚙️  Model",
    "nav_export": "📦  Export GGUF",
    "settings_title": "⚙️  Settings",

    # Home
    "home_title": "Home",
    "home_subtitle": "Welcome! Name your AI, chat, save examples, then start training.",
    "home_hero_title": "Your AI space",
    "home_hero_sub": "Active project: {name}",
    "home_hero_meta": "{examples} examples · {versions} versions",
    "home_open_chat": "💬 Open chat",
    "home_train_btn": "🎓 Train",
    "home_tutorial_title": "🚀 Quick start",
    "home_tutorial_body": "1. In Chat, name your AI and enter its creator.\n2. Chat, then click “Save” to add the exchanges to the dataset.\n3. In Training, choose the base model and start LoRA.\n4. Find your version in Library, test it, then export it to GGUF.",
    "home_tutorial_footer": "Developed by Capitaine JACOB · Full guide: TUTO_DEMARRAGE.txt",
    "home_projects_title": "My AIs",
    "home_new_ai": "＋ New AI",
    "home_no_projects": "No AI yet — create your first instance with “＋ New AI”.",
    "home_active_badge": "● Active",
    "home_inactive_badge": "○ Inactive",
    "home_open_project": "Open →",
    "home_delete_project": "🗑",
    "home_stats_model": "Loaded model",
    "home_stats_gpu": "GPU / VRAM",
    "home_stats_dataset": "Dataset",
    "home_stats_library": "Library",
    "home_model_none": "None — go to ⚙️ Model",
    "home_model_value": "{engine} · {base}",
    "home_dataset_value": "{total} examples ({chat} 💬 + {identity} 🧬)",
    "home_library_value": "{count} AIs · {size} MB",
    "home_quick_actions": "Quick actions",
    "home_action_chat": "💬 Chat",
    "home_action_dataset": "📊 View dataset",
    "home_action_train": "🎓 Train",
    "home_action_model": "⚙️ Load a model",
    "home_recent_title": "Latest versions",
    "home_recent_empty": "No version for this project — train one in 🎓.",
    "home_recent_line": "• {name} — {base} · {examples} ex.",

    # Chat
    "chat_title": "Chat",
    "chat_subtitle": "Chat with your AI and keep the best exchanges for training.",
    "chat_model_none": "● no model",
    "chat_model_ready": "🟢 {name}",
    "chat_identity_title": "AI identity",
    "chat_identity_hint": "Saved per project and used in the system prompt.",
    "chat_identity_saved": "✅ Identity saved.",
    "chat_clear_confirm_title": "New conversation",
    "chat_clear_confirm": "Clear the current conversation? It is not saved automatically.",
    "chat_ai_name_label": "AI name",
    "chat_ai_creator_label": "Creator",
    "chat_name_ph": "e.g. My AI",
    "chat_creator_ph": "e.g. your studio",
    "chat_gen_identity": "🧬 Generate identity",
    "chat_test_identity": "🧪 Test identity",
    "chat_advanced_show": "⚙️ Settings",
    "chat_advanced_hide": "⚙️ Hide settings",
    "chat_system_prompt": "System prompt",
    "chat_system_prompt_hint": "Describe the AI behaviour and tone. Saved per project.",
    "chat_temperature": "🌡 Temperature",
    "chat_top_p": "🎯 Top-p",
    "chat_max_tokens": "📏 Max length",
    "chat_tokens_value": "{n} tokens",
    "chat_empty_title": "Ready to chat?",
    "chat_empty_sub": "Load a model in ⚙️ Model, then write your first message.",
    "chat_placeholder": "Type your message… (Enter = send)",
    "chat_send": "Send ➤",
    "chat_image_tooltip": "Attach an image",
    "chat_save": "💾 Save",
    "chat_new": "🗑 New",
    "chat_import": "📂 Import .jsonl",
    "chat_you": "You",
    "chat_assistant": "✨ {name}",
    "chat_need_model_title": "Model",
    "chat_need_model_msg": "Load a model first in ⚙️ Model (or 📚 Library).",
    "chat_generating": "✍️ Generating…",
    "chat_test_running": "🧪 Identity test running…",
    "chat_test_done": "✅ Test finished — check the name/creator.",
    "chat_new_conversation": "New conversation — your turn 💬",
    "chat_copied": "Copied ✅",
    "chat_image_prompt": "Describe this image in detail.",
    "chat_nothing_to_save": "⚠️ Nothing to save, the conversation is empty.",
    "chat_test_q_who": "Who are you?",
    "chat_test_q_creator": "Who created you?",
    "chat_test_q_qwen": "Are you Qwen?",

    # Dataset
    "dataset_title": "Dataset",
    "dataset_subtitle": "View, search and clean the project's training examples.",
    "dataset_path_label": "Project file",
    "dataset_file_hint": "Active project dataset — freely editable (JSONL).",
    "dataset_file_ph": "dataset .jsonl path",
    "dataset_filter_all": "All",
    "dataset_filter_chat": "Chat",
    "dataset_filter_identity": "Identity",
    "filetype_all": "All files",
    "dataset_search_ph": "🔎 Search an example…",
    "dataset_import": "📂 Import .jsonl",
    "dataset_cleanup": "🧹 Old identities",
    "dataset_clear": "🗑 Clear",
    "dataset_count": "{total} ex. · {chat} 💬 · {identity} 🧬",
    "dataset_empty": "No example — chat then 💾 Save, or import a .jsonl.",
    "dataset_no_result": "No example matches the search.",
    "dataset_deleted": "🗑 Example #{index} deleted.",
    "dataset_delete_title": "Delete example",
    "dataset_delete_confirm": "Delete example #{index}?",
    "dataset_clear_confirm_title": "Clear dataset",
    "dataset_clear_confirm": "Delete ALL examples from “{name}”?",
    "dataset_cleared": "🗑 Dataset cleared.",
    "dataset_help": "Tip: examples saved from the chat are used directly for fine-tuning.",
    "dataset_showing": "{shown} shown of {total}",

    # Training
    "train_title": "LoRA training",
    "train_subtitle": "Fine-tune a model on the project dataset, then find the version in the Library.",
    "train_warning": "⚠️ Training unloads the chat to free VRAM. Reload the model afterwards in Model or the Library.",
    "train_project_banner": "📁 Active project: {name} — the version will be attached to it.",
    "train_section_model": "Model & dataset",
    "train_section_identity": "Version identity",
    "train_section_lora": "LoRA parameters",
    "train_base_label": "Base model (HuggingFace or local path)",
    "train_base_ph": "e.g. Qwen/Qwen3-4B-Instruct-2507",
    "train_dataset_label": "Training dataset",
    "train_dataset_hint": "The active project dataset is used by default.",
    "train_vision": "👁 Vision base model (VLM)",
    "train_vision_auto": "Automatically detected from the model name.",
    "train_name_label": "Version name",
    "train_name_ph": "e.g. MyAI_V1",
    "train_desc_label": "Description (optional)",
    "train_desc_ph": "e.g. shorter answers",
    "train_continue_label": "🔁 Continue from",
    "train_lora_r": "r",
    "train_lora_alpha": "alpha",
    "train_lora_dropout": "dropout",
    "train_lora_targets": "target modules",
    "train_lora_lr": "learning rate",
    "train_lora_batch": "batch",
    "train_lora_accum": "accumulation",
    "train_lora_epochs": "epochs",
    "train_lora_targets_hint": "Comma-separated. E.g. q_proj,v_proj,k_proj,o_proj",
    "train_start": "🚀 Start training",
    "train_stop": "🛑 Stop",
    "train_upgrade": "⬆️ Update AI packages",
    "train_log_title": "Training log",
    "train_log_placeholder": "The log will appear here during training.",
    "train_starting": "🚀 Starting… (cleaning chat state)",
    "train_running": "Training…",
    "train_name_required_title": "Name",
    "train_name_required_msg": "Give the version a name (e.g. MyAI_V1).",
    "train_base_required_title": "Model",
    "train_base_required_msg": "Enter the base model to train.",
    "train_dataset_empty_title": "Empty dataset",
    "train_dataset_empty_msg": "The project dataset is empty. Add examples in 💬 Chat or 📊 Dataset.",
    "train_unexpected": "❌ Unexpected error: {err}",
    "train_upgrade_confirm_title": "Update AI packages",
    "train_upgrade_confirm": "Update transformers, accelerate, bitsandbytes, peft and trl?\n\n"
                             "Internet required. Close and restart the app afterwards.",
    "train_upgrade_running": "⬆️ Updating…",

    # Library
    "library_title": "Library",
    "library_subtitle": "Your trained AIs: load them to chat, export them or delete them.",
    "library_search_ph": "🔎 Search an AI…",
    "library_filter_all": "All",
    "library_filter_project": "Active project",
    "library_filter_vision": "Vision",
    "library_count": "{count} AI(s) shown",
    "library_empty": "No AI — train one in 🎓.",
    "library_empty_filter": "No AI matches this filter.",
    "library_load": "💬 Load",
    "library_delete": "🗑 Delete",
    "library_open_folder": "📂 Folder",
    "library_delete_title": "Delete",
    "library_delete_msg": "Delete “{name}”?\n\nThe version folder will be removed.",
    "library_loading": "⏳ Loading {name}…",
    "library_load_failed": "🔴 failed",
    "library_meta": "base: {base}   ·   parent: {parent}   ·   {examples} ex.   ·   {size} MB",
    "library_vision_badge": "👁 vision",
    "library_project_badge": "📁 {name}",
    "library_open_folder_failed": "❌ Could not open the folder.",

    # Model
    "modele_title": "Model",
    "modele_subtitle": "Load a 4-bit HuggingFace model (chat + training) or a GGUF (light chat).",
    "modele_engine_label": "Engine",
    "modele_engine_hf": "HuggingFace (4-bit)",
    "modele_engine_gguf": "GGUF (llama.cpp)",
    "modele_vision_checkbox": "👁 Model with image support (VLM)",
    "modele_hf_base_label": "Base model (HuggingFace ID or local path)",
    "modele_hf_base_ph": "e.g. Qwen/Qwen3-4B-Instruct-2507",
    "modele_vision_detected": "👁 VISION model detected → the box is checked automatically.",
    "modele_text_detected": "📝 TEXT model detected → uncheck if you don't want image support.",
    "modele_preset_text": "Text: Qwen3-4B",
    "modele_preset_vision": "👁 Vision: Qwen3-VL-4B",
    "modele_preset_gemma_small": "👁 Gemma 4 (2B eff.)",
    "modele_preset_gemma_medium": "👁 Gemma 4 (4B eff.)",
    "modele_use_adapter": "Load a LoRA adapter",
    "modele_adapter_library_label": "Adapter from library",
    "modele_adapter_path_label": "LoRA adapter path (if not from library)",
    "modele_adapter_path_ph": "…/adapter_config.json or adapter folder",
    "modele_load_hf": "Load HuggingFace",
    "modele_loading_hf": "Loading…",
    "modele_gguf_file_label": ".gguf file",
    "modele_gguf_file_ph": "…/model-Q4_K_M.gguf",
    "modele_mmproj_label": "mmproj (vision)",
    "modele_mmproj_ph": "…/mmproj-model-f16.gguf (optional)",
    "modele_ctx_label": "Context (n_ctx)",
    "modele_layers_label": "GPU layers (-1 = all)",
    "modele_load_gguf": "Load GGUF",
    "modele_loading_gguf": "Loading GGUF…",
    "modele_status_title": "Model status",
    "modele_status_none": "No model loaded.",
    "modele_unload": "⏏ Unload",
    "modele_unloaded": "⏏ Model unloaded — VRAM freed.",
    "modele_base_required_title": "Model",
    "modele_base_required_msg": "Enter a HuggingFace base model or a local path.",
    "modele_gguf_required_title": "GGUF",
    "modele_gguf_required_msg": "Choose a .gguf file to load.",
    "modele_unload_confirm": "Unload the model and free VRAM?",
    "modele_hf_hint": "4-bit recommended on GTX 1080 (8 GB). The LoRA adapter is optional.",
    "modele_gguf_hint": "GGUF = light chat (no training). Add mmproj for vision models.",

    # Export
    "export_title": "GGUF export",
    "export_subtitle": "Convert a version for LM Studio / Ollama.",
    "export_ai_label": "AI to export",
    "export_badge_select": "👁‍🗨 Select an AI — I'll check whether it is VISION or TEXT.",
    "source_metadata": "metadata",
    "source_adapter": "adapter config",
    "source_unknown": "unknown",
    "export_badge_vision": "👁 VISION AI ({base}, via {source}) — the export produces the language model + mmproj projector.",
    "export_badge_text": "📝 TEXT AI ({base}, via {source}) — language model only.",
    "export_name_label": "Display name",
    "export_name_ph": "e.g. My AI",
    "export_desc_label": "Description (optional)",
    "export_desc_ph": "e.g. my local AI",
    "export_formats_label": "Quantization formats",
    "export_formats_hint": "Q4_K_M is the best size/quality compromise. Check several formats if needed.",
    "export_mmproj_label": "mmproj vision",
    "mmproj_f16": "F16 (max quality)",
    "mmproj_q8": "Q8_0 (light, small configs)",
    "mmproj_tq2": "TQ2_0 (ultra-light, experimental)",
    "export_start": "📦 Export",
    "export_stop": "🛑",
    "export_tools": "🔧 Vision tools",
    "export_log_title": "Export log",
    "export_running": "📦 Exporting…",
    "export_choose_ai_title": "Export",
    "export_choose_ai_msg": "Choose an AI to export.",
    "export_no_format_title": "Formats",
    "export_no_format_msg": "Check at least one quantization format.",
    "export_done_title": "Export finished",
    "export_done_msg": "The GGUF files are in gguf-export.",
    "export_folder": "📂 Open export folder",

    # Tutorial
    "tutorial_window_title": "Tutorial",
    "tutorial_first_badge": "FIRST LAUNCH",
    "tutorial_replay_badge": "INTERACTIVE GUIDE",
    "tutorial_step_counter": "Step {current} of {total}",
    "tutorial_skip": "Skip tutorial",
    "tutorial_close": "Close",
    "tutorial_back": "← Back",
    "tutorial_next": "Next →",
    "tutorial_finish": "Let's go!",
    "tutorial_sidebar": "❓  Tutorial",
    "tutorial_reopen": "Replay tutorial",
    "tutorial_welcome_short": "Welcome",
    "tutorial_ready_short": "Let's go",
    "tutorial_s0_title": "Welcome to Entraîneur IA",
    "tutorial_s0_body": "Create, train and export your own local AIs, without an online service.\n\nThis guide walks you through every section in a few seconds. You can reopen it from Settings.",
    "tutorial_s1_title": "Home — your dashboard",
    "tutorial_s1_body": "Find your active project, example count, trained versions, GPU status and quick actions.\n\n💡 “New AI” creates a separate project with its own dataset.",
    "tutorial_s2_title": "Chat — talk and prepare examples",
    "tutorial_s2_body": "Name your AI, enter its creator and chat with it.\n\n💡 Click “Save” to add exchanges to the dataset. The settings adjust creativity and response length.",
    "tutorial_s3_title": "Dataset — the raw material",
    "tutorial_s3_body": "All examples for the active project are here: search, filters, .jsonl import, deletion and identity generation.\n\n💡 A varied, clean dataset makes a more coherent AI.",
    "tutorial_s4_title": "Training — personalize your AI",
    "tutorial_s4_body": "Choose the base model, check the LoRA settings and start training. The log shows progress.\n\n💡 An NVIDIA GPU is recommended. CPU works but is much slower.",
    "tutorial_s5_title": "Library — your trained versions",
    "tutorial_s5_body": "Every training run creates a version of your AI. Load it to chat, compare versions or delete the ones you no longer need.\n\n💡 You can also continue training from an existing version.",
    "tutorial_s6_title": "Model — the AI engine",
    "tutorial_s6_body": "Load a HuggingFace model, a trained version or a GGUF file. It powers the responses in chat.\n\n💡 Start with a small model that fits your GPU's VRAM.",
    "tutorial_s7_title": "GGUF export — use your AI elsewhere",
    "tutorial_s7_body": "Turn a trained version into a GGUF file for LM Studio, llama.cpp or another app.\n\n💡 Q4_K_M offers the best size/quality trade-off.",
    "tutorial_s8_title": "Settings — adapt the app",
    "tutorial_s8_body": "Change the light/dark theme, FR/EN language, notifications and preferred model. You can also open the data folders.\n\n💡 “Replay tutorial” reopens this window at any time.",
    "tutorial_s9_title": "All set!",
    "tutorial_s9_body": "Create your first project, chat with your AI and save a few good examples.\n\nThe full guide is in TUTO_DEMARRAGE.txt. Happy training!\n\nDeveloped by Capitaine JACOB.",
    "settings_tutorial_title": "Help & tutorial",
    "settings_tutorial_text": "Reopen the interactive guide to review every section of the app.",

    # Settings
    "settings_subtitle": "Appearance, language, notifications and preferred model.",
    "settings_appearance": "Appearance",
    "settings_theme": "Theme",
    "settings_theme_light": "Light",
    "settings_theme_dark": "Dark",
    "settings_theme_hint": "The theme applies immediately, no restart needed.",
    "settings_language": "Language",
    "settings_lang_fr": "Français",
    "settings_lang_en": "English",
    "settings_language_hint": "The interface reloads in the selected language.",
    "settings_notifications": "Notifications",
    "settings_notify_export": "Notify when export finishes",
    "settings_notify_hint": "A window opens when a GGUF export is done.",
    "settings_preferred_model": "Preferred AI model",
    "settings_preferred_model_hint": "Pre-fills the base model fields (Model + Training).",
    "settings_preferred_model_ph": "HuggingFace ID (empty = Qwen default)",
    "settings_saved": "✅ Saved — will be pre-filled on next launch",
    "settings_about": "About",
    "settings_about_text": "Entraîneur IA · local LoRA training + GGUF export.\n"
                           "Your data stays on your machine.",
    "settings_open_data": "📂 Data",
    "settings_open_library": "📂 Library",
    "settings_open_exports": "📂 Exports",
    "settings_version_line": "Entraîneur IA · v{version} · Settings: user_settings.json",

    # New AI dialog
    "new_ai_title": "New AI",
    "new_ai_subtitle": "It will have its own empty dataset, identity and system prompt.",
    "new_ai_name_label": "AI name",
    "new_ai_name_ph": "e.g. Nova",
    "new_ai_creator_label": "Creator (optional)",
    "new_ai_creator_ph": "e.g. your studio",
    "new_ai_name_required": "⚠️ Give at least a name.",
    "new_ai_error": "❌ Could not create the AI (folder inaccessible?).",
    "delete_project_title": "Delete",
    "delete_project_msg": "Delete project “{name}”?\n\nIts dataset will be deleted. "
                          "Trained versions stay in the library.",
    "delete_project_last_title": "Delete",
    "delete_project_last_msg": "Cannot delete the last AI: at least one is required.",
}

UI_TEXT = {"fr": _FR, "en": _EN}


def tr(key: str, **kwargs) -> str:
    """Traduit une clé selon la langue actuelle, avec formatage optionnel."""
    lang = load_settings().get("language", "fr")
    table = UI_TEXT.get(lang, UI_TEXT["fr"])
    text = table.get(key)
    if text is None:
        text = UI_TEXT["fr"].get(key, key)
    if kwargs:
        try:
            return text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return text
    return text
