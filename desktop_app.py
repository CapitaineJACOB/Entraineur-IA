"""
Entraîneur IA — interface desktop (thème clair/sombre, FR/EN).
=============================================================
Dashboard, chat à bulles + images, dataset visuel, entraînement LoRA,
bibliothèque, chargement de modèle et export GGUF.
Le moteur IA reste dans core.py ; ce fichier ne gère que l'interface.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from datetime import datetime
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image

# Windows en français = console cp1252 par défaut : le moindre print/log avec
# un emoji (📚, ✅...) fait planter avec "'charmap' codec can't encode...".
# On force l'UTF-8 partout AVANT d'importer torch/transformers.
from utils_app import ensure_stdio_utf8  # noqa: E402

ensure_stdio_utf8()

# Dossier de l'app (ou du .exe) = dossier de travail
if getattr(sys, "frozen", False):
    ROOT_DIR = os.path.dirname(sys.executable)
else:
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.join(ROOT_DIR, "app")
os.chdir(ROOT_DIR)
sys.path.insert(0, APP_DIR)

from config import (  # noqa: E402
    DEFAULT_ADAPTER_PATH,
    DEFAULT_BASE_MODEL_ID,
    DEFAULT_DATASET_PATH,
    DEFAULT_GEN_PARAMS,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_VISION_MODEL_ID,
    GEMMA4_MODEL_ID_MEDIUM,
    GEMMA4_MODEL_ID_SMALL,
    GGUF_OUTPUT_DIR,
    LIBRARY_DIR,
    NO_LIBRARY_CHOICE,
    NO_PARENT_CHOICE,
    THEME_DARK,
    THEME_LIGHT,
)
from utils_app import (  # noqa: E402
    dataset_stats,
    entry_summary,
    folder_size_mb,
    format_gpu_line,
    get_gpu_status,
    read_dataset_entries_with_index,
)
from core import (  # noqa: E402
    STATE,
    build_llama_multimodal_tools,
    delete_ai_from_library,
    detect_ai_is_vision,
    export_gguf,
    generate_identity_examples,
    get_loaded_model_info,
    import_jsonl_file,
    is_vision_model_id,
    list_library_ais,
    load_ai_from_library,
    load_ai_metadata,
    load_gguf_model,
    load_hf_model,
    predict,
    remove_old_identity_examples,
    request_stop,
    run_training,
    save_conversation_for_training,
    unload_current_model,
    upgrade_ai_packages,
)
from settings import load_settings, set_setting, tr  # noqa: E402
from projects import (  # noqa: E402
    count_project_versions,
    create_project,
    delete_project,
    ensure_migrated,
    get_active_project,
    get_active_slug,
    list_project_versions,
    list_projects,
    project_name,
    set_active,
    suggest_version_name,
    touch,
    update_project,
)

APP_VERSION = "1.1"

# ---------------------------------------------------------------------------
# Thème CustomTkinter (turquoise) + mode clair/sombre
# ---------------------------------------------------------------------------
_initial_settings = load_settings()
ctk.set_appearance_mode(_initial_settings.get("theme", "light"))
_THEME_FILE = os.path.join(APP_DIR, "theme_entraineur.json")
try:
    ctk.set_default_color_theme(_THEME_FILE if os.path.isfile(_THEME_FILE) else "blue")
except Exception:
    ctk.set_default_color_theme("blue")


def get_active_theme() -> dict:
    """Retourne la palette courante selon les paramètres."""
    s = load_settings()
    return THEME_DARK if s.get("theme") == "dark" else THEME_LIGHT


C = get_active_theme()


def _font(size: int = 13, weight: str = "normal") -> ctk.CTkFont:
    return ctk.CTkFont(family="Segoe UI", size=size, weight=weight)


def _short(text: str, limit: int = 26) -> str:
    text = text or ""
    return text if len(text) <= limit else text[: max(1, limit - 1)] + "…"


class EntraineurIA(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title(tr("app_title"))
        self.geometry("1320x860")
        _saved_geometry = (_initial_settings.get("window_geometry") or "").strip()
        if _saved_geometry:
            try:
                self.geometry(_saved_geometry)
            except Exception:
                pass
        self.minsize(1080, 700)
        self.configure(fg_color=C["bg"])
        try:
            self.iconbitmap(os.path.join(APP_DIR, "icon.ico"))
        except Exception:
            pass

        # --- état persistant à travers les reconstructions d'UI ---
        self.chat_history: list[dict] = []
        self._current_image: str | None = None
        self._current_thumb: ctk.CTkImage | None = None
        self._chat_busy = False
        self._chat_generation = 0
        self._advanced_visible = False
        self._current_page = "home"
        self._pages: dict[str, ctk.CTkFrame] = {}
        self._nav_btns: dict[str, ctk.CTkButton] = {}
        self._train_name_suggested = ""
        self.ds_filter_key = "all"
        self.lib_filter_key = "all"

        self.engine_var = ctk.StringVar(value="hf")
        self.temp_var = ctk.DoubleVar(value=float(DEFAULT_GEN_PARAMS.get("temperature", 0.7)))
        self.topp_var = ctk.DoubleVar(value=float(DEFAULT_GEN_PARAMS.get("top_p", 0.9)))
        self.maxtok_var = ctk.IntVar(value=int(DEFAULT_GEN_PARAMS.get("max_new_tokens", 512)))
        self.theme_var = ctk.StringVar(value=load_settings().get("theme", "light"))
        self.lang_var = ctk.StringVar(value=load_settings().get("language", "fr"))
        self.notify_var = ctk.BooleanVar(value=bool(load_settings().get("export_notification", True)))

        # Instances d'IA : migration du dataset actuel si premier lancement.
        try:
            ensure_migrated()
        except Exception:
            pass

        self._build_layout()
        self._apply_preferred_model()
        self._apply_project_context()
        self.show_page("home")
        self.after(300, self._tick_status)
        self.after(300, self.refresh_all)
        self.after(900, self._maybe_show_tutorial)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self):
        """Fermeture propre : persiste le modèle préféré puis quitte."""
        try:
            if hasattr(self, "pref_model_entry"):
                set_setting("preferred_model", self.pref_model_entry.get().strip())
            set_setting("window_geometry", self.geometry())
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass

    # ================================================================ layout
    def _build_layout(self):
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ---------- sidebar ----------
        sb = ctk.CTkFrame(self, width=238, corner_radius=0, fg_color=C["sidebar"],
                          border_width=0)
        sb.grid(row=0, column=0, sticky="nsew")
        sb.grid_propagate(False)
        self.sidebar = sb

        brand = ctk.CTkFrame(sb, fg_color="transparent")
        brand.pack(fill="x", padx=18, pady=(22, 8))
        ctk.CTkLabel(brand, text="E", width=42, height=42, corner_radius=12,
                     fg_color=C["accent"], text_color=C["accent_text"],
                     font=_font(22, "bold")).pack(side="left", padx=(0, 10))
        btxt = ctk.CTkFrame(brand, fg_color="transparent")
        btxt.pack(side="left", fill="x", expand=True)
        self._label(btxt, tr("app_title"), 17, "bold").pack(anchor="w")
        self._label(btxt, tr("app_tagline"), 11, color=C["muted"]).pack(anchor="w")

        # Pastille projet actif : cliquer revient à l'accueil (sélecteur d'IA).
        self.project_pill = ctk.CTkButton(
            sb, text="📁 …", anchor="w", height=36, corner_radius=10,
            fg_color=C["nav_active"], hover_color=C["card_alt"],
            text_color=C["nav_active_text"], font=_font(12, "bold"),
            command=lambda: self.show_page("home"))
        self.project_pill.pack(fill="x", padx=12, pady=(8, 6))

        nav = [
            ("home", tr("nav_home")),
            ("chat", tr("nav_chat")),
            ("dataset", tr("nav_dataset")),
            ("train", tr("nav_train")),
            ("library", tr("nav_library")),
            ("modele", tr("nav_modele")),
            ("export", tr("nav_export")),
        ]
        for key, label in nav:
            b = ctk.CTkButton(
                sb, text=label, anchor="w", height=42, corner_radius=10,
                fg_color="transparent", hover_color=C["card_alt"],
                text_color=C["text"], font=_font(14),
                command=lambda k=key: self.show_page(k))
            b.pack(fill="x", padx=12, pady=2)
            self._nav_btns[key] = b

        # ---------- bas de sidebar ----------
        footer = ctk.CTkFrame(sb, fg_color="transparent")
        footer.pack(side="bottom", fill="x", padx=12, pady=12)
        status_box = ctk.CTkFrame(footer, fg_color="transparent")
        status_box.pack(fill="x", pady=(0, 8))
        self.side_model = self._label(status_box, tr("chat_model_none"), 12, color=C["muted"])
        self.side_model.pack(fill="x", pady=(0, 4))
        self.side_gpu = self._label(status_box, "…", 11, color=C["muted"], wraplength=200,
                                    justify="left")
        self.side_gpu.pack(fill="x")
        self.tutorial_btn = ctk.CTkButton(
            footer, text=tr("tutorial_sidebar"), anchor="w", height=36, corner_radius=10,
            fg_color="transparent", hover_color=C["card_alt"], text_color=C["text"],
            font=_font(13), command=self._show_tutorial)
        self.tutorial_btn.pack(fill="x", pady=(0, 2))
        self.settings_btn = ctk.CTkButton(
            footer, text=tr("settings_title"), anchor="w", height=40, corner_radius=10,
            fg_color="transparent", hover_color=C["card_alt"], text_color=C["accent"],
            font=_font(14, "bold"), command=lambda: self.show_page("settings"))
        self.settings_btn.pack(fill="x")
        self._nav_btns["settings"] = self.settings_btn

        # ---------- contenu ----------
        self.content = ctk.CTkFrame(self, fg_color=C["bg"], corner_radius=0)
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        self._pages["home"] = self._build_home()
        self._pages["chat"] = self._build_chat()
        self._pages["dataset"] = self._build_dataset()
        self._pages["train"] = self._build_train()
        self._pages["library"] = self._build_library()
        self._pages["modele"] = self._build_modele()
        self._pages["export"] = self._build_export()
        self._pages["settings"] = self._build_settings()

    def show_page(self, key: str):
        self._current_page = key
        for page in self._pages.values():
            try:
                page.pack_forget()
            except Exception:
                pass
        try:
            self._pages[key].pack(fill="both", expand=True)
        except Exception:
            pass
        for k, btn in self._nav_btns.items():
            active = (k == key)
            if k == "settings":
                btn.configure(fg_color=C["nav_active"] if active else "transparent",
                              text_color=C["nav_active_text"] if active else C["accent"])
            else:
                btn.configure(fg_color=C["nav_active"] if active else "transparent",
                              text_color=C["nav_active_text"] if active else C["text"])
        if key == "home":
            self._refresh_home()
        elif key == "dataset":
            self._refresh_dataset()
        elif key in ("library", "modele", "train", "export"):
            self._refresh_library_widgets()
        elif key == "chat":
            self._refresh_model_badge()

    # ================================================================ helpers
    def _label(self, parent, text, size=13, weight="normal", color=None, **kw):
        return ctk.CTkLabel(parent, text=text, font=_font(size, weight),
                            text_color=color or C["text"], **kw)

    def _section(self, parent, text):
        return self._label(parent, text, 14, "bold").pack(anchor="w", padx=16, pady=(14, 6))

    def _entry(self, parent, placeholder="", **kw):
        return ctk.CTkEntry(parent, placeholder_text=placeholder,
                            placeholder_text_color=C["muted"],
                            fg_color=C["card_alt"], border_color=C["border"],
                            text_color=C["text"], font=_font(13), **kw)

    def _btn(self, parent, text, command=None, kind="secondary", **kw):
        if kind == "primary":
            fg, hover, txt = C["accent"], C["accent_hover"], C["accent_text"]
        elif kind == "danger":
            fg, hover, txt = C["danger"], C["danger_hover"], "#FFFFFF"
        elif kind == "ghost":
            fg, hover, txt = "transparent", C["card_alt"], C["text"]
        else:
            fg, hover, txt = C["card_alt"], C["border"], C["text"]
        params = dict(fg_color=fg, hover_color=hover, text_color=txt,
                      corner_radius=8, height=34, font=_font(13))
        params.update(kw)
        return ctk.CTkButton(parent, text=text, command=command, **params)

    def _check(self, parent, text, variable, command=None, **kw):
        params = dict(fg_color=C["accent"], hover_color=C["accent_hover"],
                      border_color=C["border"], checkmark_color=C["accent_text"],
                      text_color=C["text"], font=_font(12))
        params.update(kw)
        return ctk.CTkCheckBox(parent, text=text, variable=variable,
                               command=command, **params)

    def _radio(self, parent, text, variable, value, command=None, **kw):
        params = dict(fg_color=C["accent"], hover_color=C["accent_hover"],
                      border_color=C["border"], text_color=C["text"],
                      font=_font(13))
        params.update(kw)
        return ctk.CTkRadioButton(parent, text=text, variable=variable, value=value,
                                  command=command, **params)

    def _option(self, parent, values, command=None, width=180, **kw):
        params = dict(values=values, command=command, width=width,
                      fg_color=C["card_alt"], button_color=C["border"],
                      button_hover_color=C["accent"], text_color=C["text"],
                      dropdown_fg_color=C["card"], dropdown_hover_color=C["nav_active"],
                      dropdown_text_color=C["text"], font=_font(12),
                      corner_radius=8)
        params.update(kw)
        return ctk.CTkOptionMenu(parent, **params)

    def _header(self, parent, title: str, subtitle: str):
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.pack(fill="x", padx=28, pady=(22, 8))
        self._label(box, title, 24, "bold").pack(anchor="w")
        self._label(box, subtitle, 13, color=C["muted"], wraplength=920,
                    justify="left").pack(anchor="w", pady=(2, 0))
        return box

    def _card(self, parent, **kw):
        return ctk.CTkFrame(parent, fg_color=C["card"], corner_radius=14,
                            border_width=1, border_color=C["border"], **kw)

    def _run_bg(self, target, on_done=None):
        def wrapper():
            try:
                result = target()
            except Exception as e:  # noqa: BLE001
                result = f"❌ {e}"
                if isinstance(e, (UnicodeEncodeError, UnicodeDecodeError)):
                    try:
                        import traceback as _tb
                        detail = (
                            f"[{datetime.now().isoformat()}] {type(e).__name__}\n"
                            f"objet fautif (50 avant/après) : "
                            f"{ascii(getattr(e, 'object', ''))[max(0, getattr(e, 'start', 0) - 50):][:120]}\n"
                            f"traceback:\n{''.join(_tb.format_exception(type(e), e, e.__traceback__))}\n"
                            f"{'-' * 60}\n"
                        )
                        with open(os.path.join(ROOT_DIR, "diagnostic_crash.log"),
                                  "a", encoding="utf-8", errors="replace") as _f:
                            _f.write(ascii(detail) + "\n")
                        result += "\n\n🔬 Détail enregistré dans diagnostic_crash.log (à la racine)."
                    except Exception:
                        pass
            if on_done:
                self.after(0, lambda: on_done(result))
        threading.Thread(target=wrapper, daemon=True).start()

    @staticmethod
    def _set_text(widget: ctk.CTkTextbox, text: str):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text or "")
        try:
            widget.see("end")
        except Exception:
            pass

    @staticmethod
    def _text_value(widget) -> str:
        try:
            return widget.get("1.0", "end").rstrip("\n")
        except Exception:
            return ""

    @staticmethod
    def _entry_value(widget) -> str:
        try:
            return widget.get()
        except Exception:
            return ""

    @staticmethod
    def _label_value(widget) -> str:
        try:
            return widget.cget("text")
        except Exception:
            return ""

    @staticmethod
    def _set_entry(widget, value: str):
        try:
            widget.delete(0, "end")
            if value:
                widget.insert(0, value)
            else:
                # Réaffiche le placeholder après un effacement programmatique.
                try:
                    widget._activate_placeholder()
                except Exception:
                    pass
        except Exception:
            pass

    # ================================================================ statut
    def _refresh_model_badge(self):
        try:
            info = get_loaded_model_info()
            if info.get("loaded"):
                base = (info.get("base_model_id") or "?").split("/")[-1]
                self.chat_model_dot.configure(text=tr("chat_model_ready", name=base),
                                              text_color=C["success"])
            else:
                self.chat_model_dot.configure(text=tr("chat_model_none"),
                                              text_color=C["muted"])
        except Exception:
            pass

    def _tick_status(self):
        try:
            info = get_loaded_model_info()
            gpu = info.get("gpu") or get_gpu_status()
            if info.get("loaded"):
                eng = "HuggingFace" if info.get("engine") == "hf" else "GGUF"
                vis = " · 👁" if info.get("is_vision") else ""
                base = (info.get("base_model_id") or "?").split("/")[-1]
                self.side_model.configure(text=f"🟢 {eng} · {base}{vis}",
                                          text_color=C["success"])
            else:
                self.side_model.configure(text=tr("chat_model_none"), text_color=C["muted"])
            self.side_gpu.configure(text=format_gpu_line(gpu, lang=self.lang_var.get()))
            if hasattr(self, "home_gpu"):
                self.home_gpu.configure(text=format_gpu_line(gpu, lang=self.lang_var.get()))
            self._refresh_model_badge()
        except Exception:
            pass
        self.after(2500, self._tick_status)

    def refresh_all(self):
        for fn in (self._refresh_library_widgets, self._refresh_home,
                   self._refresh_dataset_count):
            try:
                fn()
            except Exception:
                pass

    # ================================================================ HOME
    def _build_home(self):
        page = ctk.CTkFrame(self.content, fg_color=C["bg"])
        body = ctk.CTkScrollableFrame(page, fg_color=C["bg"])
        body.pack(fill="both", expand=True)
        self._header(body, tr("home_title"), tr("home_subtitle"))

        # --- héros ---
        hero = self._card(body)
        hero.pack(fill="x", padx=28, pady=8)
        left = ctk.CTkFrame(hero, fg_color="transparent")
        left.pack(side="left", fill="x", expand=True, padx=20, pady=18)
        self.home_hero_title = self._label(left, tr("home_hero_title"), 22, "bold")
        self.home_hero_title.pack(anchor="w")
        self.home_hero_sub = self._label(left, tr("home_hero_sub", name="…"), 13,
                                         color=C["muted"])
        self.home_hero_sub.pack(anchor="w", pady=(4, 0))
        self.home_hero_meta = self._label(left, "…", 12, color=C["accent"])
        self.home_hero_meta.pack(anchor="w", pady=(6, 0))
        right = ctk.CTkFrame(hero, fg_color="transparent")
        right.pack(side="right", padx=20, pady=18)
        self._btn(right, tr("home_open_chat"), lambda: self.show_page("chat"),
                  kind="primary", width=150).pack(side="left", padx=(0, 8))
        self._btn(right, tr("home_train_btn"), lambda: self.show_page("train"),
                  width=130).pack(side="left")

        # --- mini tutoriel de démarrage ---
        tuto = self._card(body)
        tuto.pack(fill="x", padx=28, pady=8)
        self._label(tuto, tr("home_tutorial_title"), 15, "bold").pack(
            anchor="w", padx=16, pady=(14, 4))
        self._label(tuto, tr("home_tutorial_body"), 12, color=C["text"],
                    justify="left", anchor="w", wraplength=900).pack(
            fill="x", padx=16, pady=(0, 8))
        self._label(tuto, tr("home_tutorial_footer"), 11, color=C["accent"]).pack(
            anchor="w", padx=16, pady=(0, 14))

        # --- Mes IA ---
        proj_card = self._card(body)
        proj_card.pack(fill="x", padx=28, pady=8)
        proj_head = ctk.CTkFrame(proj_card, fg_color="transparent")
        proj_head.pack(fill="x", padx=16, pady=(14, 6))
        self._label(proj_head, tr("home_projects_title"), 15, "bold").pack(side="left")
        self._btn(proj_head, tr("home_new_ai"), self._new_project_dialog,
                  kind="primary", height=32).pack(side="right")
        self.home_projects = ctk.CTkFrame(proj_card, fg_color="transparent")
        self.home_projects.pack(fill="x", padx=10, pady=(0, 10))
        self.home_projects.grid_columnconfigure((0, 1), weight=1)
        self.home_proj_status = self._label(proj_card, "", 12, color=C["muted"])
        self.home_proj_status.pack(fill="x", padx=16, pady=(0, 12))

        # --- statistiques ---
        grid = ctk.CTkFrame(body, fg_color="transparent")
        grid.pack(fill="x", padx=28, pady=8)
        grid.grid_columnconfigure((0, 1), weight=1)
        self.home_cards: dict[str, ctk.CTkLabel] = {}

        def stat_card(parent, col, row, emoji, title, key):
            card = self._card(parent)
            card.grid(row=row, column=col, sticky="ew", padx=6, pady=6)
            self._label(card, f"{emoji}  {title}", 12, color=C["muted"]).pack(
                anchor="w", padx=16, pady=(14, 2))
            val = self._label(card, "…", 16, "bold", wraplength=380, justify="left")
            val.pack(anchor="w", padx=16, pady=(0, 14))
            self.home_cards[key] = val

        stat_card(grid, 0, 0, "🤖", tr("home_stats_model"), "model")
        stat_card(grid, 1, 0, "🎮", tr("home_stats_gpu"), "gpu")
        self.home_gpu = self.home_cards["gpu"]
        stat_card(grid, 0, 1, "📊", tr("home_stats_dataset"), "dataset")
        stat_card(grid, 1, 1, "📚", tr("home_stats_library"), "library")

        # --- actions rapides ---
        act = self._card(body)
        act.pack(fill="x", padx=28, pady=8)
        self._label(act, tr("home_quick_actions"), 15, "bold").pack(
            anchor="w", padx=16, pady=(14, 8))
        row = ctk.CTkFrame(act, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 14))
        for label, target in [
            (tr("home_action_chat"), "chat"),
            (tr("home_action_dataset"), "dataset"),
            (tr("home_action_train"), "train"),
            (tr("home_action_model"), "modele"),
        ]:
            self._btn(row, label, lambda t=target: self.show_page(t),
                      height=34).pack(side="left", padx=4)

        # --- dernières versions ---
        last = self._card(body)
        last.pack(fill="x", padx=28, pady=8)
        self._label(last, tr("home_recent_title"), 15, "bold").pack(
            anchor="w", padx=16, pady=(14, 4))
        self.home_recent = self._label(last, "…", 12, color=C["muted"],
                                       justify="left", anchor="w", wraplength=880)
        self.home_recent.pack(fill="x", padx=16, pady=(0, 14))
        return page

    def _refresh_home(self):
        if not hasattr(self, "home_cards"):
            return
        slug = get_active_slug()
        p = get_active_project() or {}
        name = p.get("name") or "—"
        try:
            st = dataset_stats(self._dataset_path())
        except Exception:
            st = {"total": 0, "conversations": 0, "identity": 0}
        try:
            versions = count_project_versions(slug)
        except Exception:
            versions = 0
        self.home_hero_sub.configure(text=tr("home_hero_sub", name=name))
        self.home_hero_meta.configure(
            text=tr("home_hero_meta", examples=st.get("total", 0), versions=versions))

        info = get_loaded_model_info()
        if info.get("loaded"):
            eng = "HuggingFace" if info.get("engine") == "hf" else "GGUF"
            base = (info.get("base_model_id") or "?").split("/")[-1]
            self.home_cards["model"].configure(text=tr("home_model_value", engine=eng, base=base))
        else:
            self.home_cards["model"].configure(text=tr("home_model_none"))
        self.home_cards["dataset"].configure(
            text=tr("home_dataset_value", total=st.get("total", 0),
                    chat=st.get("conversations", 0), identity=st.get("identity", 0)))
        try:
            names = list_library_ais()
            total_mb = sum(folder_size_mb(os.path.join(LIBRARY_DIR, n)) for n in names)
            self.home_cards["library"].configure(
                text=tr("home_library_value", count=len(names),
                        size=f"{total_mb:.1f}"))
        except Exception:
            pass
        try:
            names = list_project_versions(slug) if slug else []
            if names:
                lines = []
                for n in names[:5]:
                    m = load_ai_metadata(n) or {}
                    base = (m.get("base_model") or "?").split("/")[-1]
                    lines.append(tr("home_recent_line", name=n, base=base,
                                    examples=m.get("trained_on_examples", "?")))
                self.home_recent.configure(text="\n".join(lines))
            else:
                self.home_recent.configure(text=tr("home_recent_empty"))
        except Exception:
            pass
        try:
            self._refresh_projects_section()
        except Exception:
            pass

    # ================================================================ PROJETS
    def _refresh_projects_section(self):
        if not hasattr(self, "home_projects"):
            return
        for w in self.home_projects.winfo_children():
            try:
                w.destroy()
            except Exception:
                pass
        try:
            projets = list_projects()
            active = get_active_slug()
        except Exception:
            return
        for idx, p in enumerate(projets):
            slug = p["slug"]
            is_active = (slug == active)
            try:
                n_ex = dataset_stats(p.get("dataset") or "")["total"]
            except Exception:
                n_ex = "?"
            try:
                n_v = count_project_versions(slug)
            except Exception:
                n_v = "?"
            card = ctk.CTkFrame(
                self.home_projects,
                fg_color=C["nav_active"] if is_active else C["card_alt"],
                corner_radius=10, border_width=2 if is_active else 1,
                border_color=C["accent"] if is_active else C["border"])
            card.grid(row=idx // 2, column=idx % 2, sticky="ew", padx=6, pady=4)
            top = ctk.CTkFrame(card, fg_color="transparent")
            top.pack(fill="x", padx=12, pady=(10, 0))
            self._label(top, _short(p.get("name", slug), 24), 14, "bold",
                        color=C["nav_active_text"] if is_active else C["text"]).pack(side="left")
            self._label(top, tr("home_active_badge") if is_active else tr("home_inactive_badge"),
                        11, color=C["accent"] if is_active else C["muted"]).pack(side="right")
            self._label(card, tr("home_hero_meta", examples=n_ex, versions=n_v),
                        12, color=C["muted"]).pack(anchor="w", padx=12)
            row = ctk.CTkFrame(card, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=(6, 10))
            if not is_active:
                self._btn(row, tr("home_open_project"), lambda s=slug: self._open_project(s),
                          kind="primary", width=92, height=30).pack(side="left", padx=4)
            self._btn(row, "🗑", lambda s=slug: self._delete_project(s),
                      kind="ghost", width=38, height=30).pack(side="right", padx=4)

    def _open_project(self, slug: str):
        try:
            if not set_active(slug):
                return
            touch(slug)
        except Exception:
            pass
        self._apply_project_context()
        for fn in (self._refresh_home, self._refresh_dataset, self._refresh_library_widgets):
            try:
                fn()
            except Exception:
                pass
        try:
            p = get_active_project() or {}
            self.home_proj_status.configure(text=f"✅ {p.get('name', slug)}",
                                            text_color=C["success"])
        except Exception:
            pass
        self.show_page("home")

    def _sync_project_labels(self, project: dict | None = None):
        """Met à jour la pastille projet et le bandeau d'entraînement sans
        toucher au contenu saisi (contrairement à _apply_project_context)."""
        try:
            p = project if project is not None else (get_active_project() or {})
        except Exception:
            p = {}
        slug = p.get("slug") or ""
        name = p.get("name") or slug or "…"
        try:
            self.project_pill.configure(text=f"📁 {_short(name, 22)}")
        except Exception:
            pass
        try:
            self.train_project_label.configure(
                text=tr("train_project_banner", name=name))
        except Exception:
            pass

    def _apply_project_context(self):
        """Applique le projet actif à tout l'espace de travail : chemins de
        dataset, identité du chat, prompt système, suggestion de nom de version,
        pastille sidebar. Appelé au démarrage et à chaque changement de projet
        (jamais à chaque visite de page, pour ne pas écraser la saisie)."""
        try:
            p = get_active_project()
        except Exception:
            p = None
        if not p:
            return
        slug = p.get("slug", "")
        for attr in ("dataset_path", "train_dataset"):
            try:
                w = getattr(self, attr, None)
                if w is not None:
                    self._set_entry(w, p.get("dataset") or DEFAULT_DATASET_PATH)
            except Exception:
                pass
        try:
            self._set_entry(self.ai_name, p.get("ai_name") or p.get("name") or "")
            self._set_entry(self.ai_creator, p.get("ai_creator") or "")
        except Exception:
            pass
        try:
            self._set_text(self.system_prompt, p.get("system_prompt") or DEFAULT_SYSTEM_PROMPT)
        except Exception:
            pass
        self._sync_project_labels(p)
        try:
            cur = (self.train_name.get() or "").strip()
            last = getattr(self, "_train_name_suggested", "")
            if not cur or cur == last:
                sug = suggest_version_name(slug)
                self._set_entry(self.train_name, sug)
                self._train_name_suggested = sug
        except Exception:
            pass
        try:
            self._clear_chat()
        except Exception:
            pass

    def _save_chat_identity(self):
        """Persiste nom/créateur/prompt système dans le projet actif."""
        try:
            slug = get_active_slug()
            if not slug:
                return
            sp = self.system_prompt.get("1.0", "end").strip()
            update_project(slug,
                           ai_name=self.ai_name.get().strip(),
                           ai_creator=self.ai_creator.get().strip(),
                           system_prompt="" if sp == DEFAULT_SYSTEM_PROMPT else sp)
            self.chat_status.configure(text=tr("chat_identity_saved"),
                                       text_color=C["success"])
        except Exception:
            pass

    def _new_project_dialog(self):
        try:
            dlg = ctk.CTkToplevel(self)
        except Exception:
            return
        dlg.title(tr("new_ai_title"))
        dlg.transient(self)
        dlg.resizable(False, False)
        try:
            dlg.configure(fg_color=C["bg"])
            dlg.iconbitmap(os.path.join(APP_DIR, "icon.ico"))
        except Exception:
            pass
        w, h = 460, 340
        self.update_idletasks()
        x = max(0, self.winfo_rootx() + (self.winfo_width() - w) // 2)
        y = max(0, self.winfo_rooty() + (self.winfo_height() - h) // 2)
        dlg.geometry(f"{w}x{h}+{x}+{y}")
        dlg.after(80, dlg.grab_set)

        self._label(dlg, tr("new_ai_title"), 18, "bold").pack(anchor="w", padx=22, pady=(20, 2))
        self._label(dlg, tr("new_ai_subtitle"), 12, color=C["muted"],
                    wraplength=400, justify="left").pack(anchor="w", padx=22, pady=(0, 12))
        self._label(dlg, tr("new_ai_name_label"), 12, color=C["muted"]).pack(anchor="w", padx=22)
        name_entry = self._entry(dlg, tr("new_ai_name_ph"), height=34)
        name_entry.pack(fill="x", padx=22, pady=(2, 8))
        self._label(dlg, tr("new_ai_creator_label"), 12, color=C["muted"]).pack(anchor="w", padx=22)
        creator_entry = self._entry(dlg, tr("new_ai_creator_ph"), height=34)
        creator_entry.pack(fill="x", padx=22, pady=(2, 10))
        status = self._label(dlg, "", 12, color=C["danger"])
        status.pack(fill="x", padx=22)

        def do_create():
            name = name_entry.get().strip()
            if not name:
                status.configure(text=tr("new_ai_name_required"))
                return
            slug = create_project(name, ai_name=name, ai_creator=creator_entry.get().strip())
            if not slug:
                status.configure(text=tr("new_ai_error"))
                return
            try:
                dlg.grab_release()
                dlg.destroy()
            except Exception:
                pass
            self._open_project(slug)

        btns = ctk.CTkFrame(dlg, fg_color="transparent")
        btns.pack(fill="x", padx=22, pady=12)
        self._btn(btns, tr("btn_create"), do_create, kind="primary").pack(side="left", padx=(0, 8))
        self._btn(btns, tr("btn_cancel"), dlg.destroy).pack(side="left")
        name_entry.bind("<Return>", lambda *_args: do_create())
        creator_entry.bind("<Return>", lambda *_args: do_create())
        name_entry.focus_set()

    def _delete_project(self, slug: str):
        try:
            name = project_name(slug)
        except Exception:
            name = slug
        try:
            if len(list_projects()) <= 1:
                messagebox.showwarning(tr("delete_project_last_title"),
                                       tr("delete_project_last_msg"))
                return
        except Exception:
            pass
        if not messagebox.askyesno(tr("delete_project_title"),
                                   tr("delete_project_msg", name=name)):
            return
        active_before = get_active_slug()
        try:
            ok, msg = delete_project(slug)
        except Exception as e:
            ok, msg = False, f"❌ {e}"
        try:
            self.home_proj_status.configure(text=("✅ " if ok else "") + msg,
                                            text_color=C["success"] if ok else C["danger"])
        except Exception:
            pass
        if ok:
            # Ne réinitialise le contexte que si le projet actif a changé.
            if slug == active_before or get_active_slug() != active_before:
                self._apply_project_context()
            for fn in (self._refresh_home, self._refresh_dataset, self._refresh_library_widgets):
                try:
                    fn()
                except Exception:
                    pass
            self.show_page("home")
    # ================================================================ MODELE
    def _build_modele(self):
        page = ctk.CTkFrame(self.content, fg_color=C["bg"])
        body = ctk.CTkScrollableFrame(page, fg_color=C["bg"])
        body.pack(fill="both", expand=True)
        self._header(body, tr("modele_title"), tr("modele_subtitle"))

        card = self._card(body)
        card.pack(fill="x", padx=28, pady=8)

        self._label(card, tr("modele_engine_label"), 13, "bold").pack(
            anchor="w", padx=16, pady=(14, 2))
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 10))
        self._radio(row, tr("modele_engine_hf"), self.engine_var, "hf",
                    self._toggle_engine).pack(side="left", padx=(0, 20))
        self._radio(row, tr("modele_engine_gguf"), self.engine_var, "gguf",
                    self._toggle_engine).pack(side="left")

        # ---- HuggingFace ----
        self.hf_frame = ctk.CTkFrame(card, fg_color="transparent")
        self._label(self.hf_frame, tr("modele_hf_base_label"), 12, color=C["muted"]).pack(anchor="w")
        self.hf_base = self._entry(self.hf_frame, tr("modele_hf_base_ph"), height=36)
        self.hf_base.insert(0, DEFAULT_BASE_MODEL_ID)
        self.hf_base.pack(fill="x", pady=4)
        self.hf_vision_indicator = self._label(self.hf_frame, "", 11, color=C["muted"],
                                               wraplength=760, justify="left")
        self.hf_vision_indicator.pack(anchor="w", pady=(0, 4))

        preset = ctk.CTkFrame(self.hf_frame, fg_color="transparent")
        preset.pack(fill="x", pady=2)
        for label, model_id, width in [
            (tr("modele_preset_text"), DEFAULT_BASE_MODEL_ID, 150),
            (tr("modele_preset_vision"), DEFAULT_VISION_MODEL_ID, 190),
            (tr("modele_preset_gemma_small"), GEMMA4_MODEL_ID_SMALL, 170),
            (tr("modele_preset_gemma_medium"), GEMMA4_MODEL_ID_MEDIUM, 170),
        ]:
            self._btn(preset, label, lambda m=model_id: self._set_hf_preset(m),
                      height=32, width=width).pack(side="left", padx=(0, 6))

        self.hf_vision = self._check(self.hf_frame, tr("modele_vision_checkbox"),
                                     ctk.BooleanVar(value=False))
        self.hf_vision.pack(anchor="w", pady=6)
        self.hf_base.bind("<FocusOut>", lambda *_args: self._update_vision_indicator())
        self.hf_base.bind("<Return>", lambda *_args: self._update_vision_indicator())

        self.hf_use_adapter = self._check(self.hf_frame, tr("modele_use_adapter"),
                                          ctk.BooleanVar(value=True))
        self.hf_use_adapter.pack(anchor="w", pady=2)
        self.hf_use_adapter.select()

        self._label(self.hf_frame, tr("modele_adapter_library_label"), 12,
                    color=C["muted"]).pack(anchor="w", pady=(6, 0))
        lib_row = ctk.CTkFrame(self.hf_frame, fg_color="transparent")
        lib_row.pack(fill="x", pady=4)
        self.hf_library = self._option(lib_row, [tr("no_library_choice")], width=340)
        self.hf_library.set(tr("no_library_choice"))
        self.hf_library.pack(side="left", fill="x", expand=True)
        self._btn(lib_row, "↻", self._refresh_library_widgets, width=40).pack(side="left", padx=6)
        self.hf_adapter = self._entry(self.hf_frame, tr("modele_adapter_path_ph"))
        self.hf_adapter.insert(0, DEFAULT_ADAPTER_PATH)
        self.hf_adapter.pack(fill="x", pady=4)

        self.hf_load_btn = self._btn(self.hf_frame, tr("modele_load_hf"),
                                     self._load_hf, kind="primary", height=38)
        self.hf_load_btn.pack(anchor="w", pady=10)
        self._label(self.hf_frame, tr("modele_hf_hint"), 11,
                    color=C["muted"], wraplength=760, justify="left").pack(anchor="w")

        # ---- GGUF ----
        self.gguf_frame = ctk.CTkFrame(card, fg_color="transparent")
        self._label(self.gguf_frame, tr("modele_gguf_file_label"), 12,
                    color=C["muted"]).pack(anchor="w")
        grow = ctk.CTkFrame(self.gguf_frame, fg_color="transparent")
        grow.pack(fill="x", pady=4)
        self.gguf_path = self._entry(grow, tr("modele_gguf_file_ph"))
        self.gguf_path.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._btn(grow, tr("btn_browse"), self._browse_gguf, width=110).pack(side="left")

        mmproj_row = ctk.CTkFrame(self.gguf_frame, fg_color="transparent")
        mmproj_row.pack(fill="x", pady=4)
        self._label(mmproj_row, tr("modele_mmproj_label"), 12,
                    color=C["muted"], width=120).pack(side="left")
        self.gguf_mmproj = self._entry(mmproj_row, tr("modele_mmproj_ph"))
        self.gguf_mmproj.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._btn(mmproj_row, tr("btn_browse"), self._browse_mmproj, width=110).pack(side="left")

        opts = ctk.CTkFrame(self.gguf_frame, fg_color="transparent")
        opts.pack(fill="x", pady=4)
        self._label(opts, tr("modele_ctx_label"), 12, color=C["muted"]).pack(
            side="left", padx=(0, 4))
        self.gguf_ctx = self._entry(opts, "4096", width=110)
        self.gguf_ctx.insert(0, "4096")
        self.gguf_ctx.pack(side="left", padx=(0, 12))
        self._label(opts, tr("modele_layers_label"), 12, color=C["muted"]).pack(
            side="left", padx=(0, 4))
        self.gguf_layers = self._entry(opts, "-1", width=110)
        self.gguf_layers.insert(0, "-1")
        self.gguf_layers.pack(side="left")

        self.gguf_load_btn = self._btn(self.gguf_frame, tr("modele_load_gguf"),
                                       self._load_gguf, kind="primary", height=38)
        self.gguf_load_btn.pack(anchor="w", pady=10)
        self._label(self.gguf_frame, tr("modele_gguf_hint"), 11,
                    color=C["muted"], wraplength=760, justify="left").pack(anchor="w")

        # ---- état ----
        status_card = self._card(body)
        status_card.pack(fill="x", padx=28, pady=8)
        head = ctk.CTkFrame(status_card, fg_color="transparent")
        head.pack(fill="x", padx=16, pady=(14, 4))
        self._label(head, tr("modele_status_title"), 14, "bold").pack(side="left")
        self._btn(head, tr("modele_unload"), self._unload_model,
                  kind="ghost", height=30).pack(side="right")
        self.model_status = ctk.CTkTextbox(status_card, height=120, fg_color=C["card_alt"],
                                           text_color=C["text"], corner_radius=10,
                                           font=_font(12))
        self.model_status.pack(fill="x", padx=16, pady=(0, 16))
        self._set_text(self.model_status, tr("modele_status_none"))
        self._update_vision_indicator()
        self._toggle_engine()
        return page

    def _toggle_engine(self):
        try:
            self.hf_frame.pack_forget()
            self.gguf_frame.pack_forget()
            if self.engine_var.get() == "hf":
                self.hf_frame.pack(fill="x", padx=16, pady=(0, 8))
            else:
                self.gguf_frame.pack(fill="x", padx=16, pady=(0, 8))
        except Exception:
            pass

    def _set_hf_preset(self, model_id: str):
        self._set_entry(self.hf_base, model_id)
        self._update_vision_indicator()

    def _update_vision_indicator(self, sync_checkbox: bool = True):
        if not hasattr(self, "hf_base") or not hasattr(self, "hf_vision_indicator"):
            return
        model_id = self.hf_base.get().strip()
        try:
            is_vis = is_vision_model_id(model_id)
        except Exception:
            is_vis = False
        if is_vis:
            self.hf_vision_indicator.configure(text=tr("modele_vision_detected"),
                                               text_color=C["accent"])
            if sync_checkbox:
                self.hf_vision.select()
        else:
            self.hf_vision_indicator.configure(text=tr("modele_text_detected"),
                                               text_color=C["muted"])
            if sync_checkbox:
                self.hf_vision.deselect()

    def _browse_gguf(self):
        p = filedialog.askopenfilename(filetypes=[("GGUF", "*.gguf"), (tr("filetype_all"), "*.*")])
        if p:
            self._set_entry(self.gguf_path, p)

    def _browse_mmproj(self):
        p = filedialog.askopenfilename(filetypes=[("GGUF mmproj", "*mmproj*.gguf"),
                                                  (tr("filetype_all"), "*.*")])
        if p:
            self._set_entry(self.gguf_mmproj, p)

    def _load_hf(self):
        base = self.hf_base.get().strip()
        if not base:
            messagebox.showwarning(tr("modele_base_required_title"),
                                   tr("modele_base_required_msg"))
            return
        lib = self.hf_library.get()
        placeholder = tr("no_library_choice")
        use_lib = bool(lib) and lib not in (placeholder, NO_LIBRARY_CHOICE)
        adapter = (os.path.join(LIBRARY_DIR, lib) if use_lib
                   else self.hf_adapter.get().strip())
        use_ad = bool(self.hf_use_adapter.get()) or use_lib
        vis = bool(self.hf_vision.get())
        self.hf_load_btn.configure(state="disabled", text=tr("modele_loading_hf"))
        self._set_text(self.model_status, tr("modele_loading_hf"))

        def done(m):
            self._set_text(self.model_status, m)
            self.hf_load_btn.configure(state="normal", text=tr("modele_load_hf"))
            self._refresh_home()
            self._refresh_model_badge()

        self._run_bg(lambda: load_hf_model(base, adapter, use_ad, vis), done)

    def _load_gguf(self):
        path = self.gguf_path.get().strip()
        if not path:
            messagebox.showwarning(tr("modele_gguf_required_title"),
                                   tr("modele_gguf_required_msg"))
            return
        mmproj = self.gguf_mmproj.get().strip() or None
        ctx = self.gguf_ctx.get().strip() or "4096"
        layers = self.gguf_layers.get().strip() or "-1"
        self.gguf_load_btn.configure(state="disabled", text=tr("modele_loading_gguf"))
        self._set_text(self.model_status, tr("modele_loading_gguf"))

        def done(m):
            self._set_text(self.model_status, m)
            self.gguf_load_btn.configure(state="normal", text=tr("modele_load_gguf"))
            self._refresh_home()
            self._refresh_model_badge()

        self._run_bg(lambda: load_gguf_model(path, ctx, layers, mmproj), done)

    def _unload_model(self):
        if not messagebox.askyesno(tr("modele_status_title"), tr("modele_unload_confirm")):
            return
        try:
            unload_current_model()
        except Exception:
            pass
        self._set_text(self.model_status, tr("modele_unloaded"))
        self._refresh_home()
        self._refresh_model_badge()

    # ================================================================ CHAT
    def _build_chat(self):
        page = ctk.CTkFrame(self.content, fg_color=C["bg"])
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(3, weight=1)

        head = ctk.CTkFrame(page, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=28, pady=(22, 2))
        left = ctk.CTkFrame(head, fg_color="transparent")
        left.pack(side="left", fill="x", expand=True)
        self._label(left, tr("chat_title"), 24, "bold").pack(anchor="w")
        self._label(left, tr("chat_subtitle"), 13, color=C["muted"],
                    wraplength=760, justify="left").pack(anchor="w", pady=(2, 0))
        self.chat_model_dot = self._label(head, tr("chat_model_none"), 12, color=C["muted"])
        self.chat_model_dot.pack(side="right", anchor="n", pady=(6, 0))

        ctrl = self._card(page)
        ctrl.grid(row=1, column=0, sticky="ew", padx=28, pady=6)
        ident = ctk.CTkFrame(ctrl, fg_color="transparent")
        ident.pack(fill="x", padx=14, pady=(12, 4))
        self._label(ident, tr("chat_identity_title"), 13, "bold").pack(side="left")
        self._label(ident, tr("chat_identity_hint"), 11, color=C["muted"]).pack(
            side="left", padx=(8, 0))

        fields = ctk.CTkFrame(ctrl, fg_color="transparent")
        fields.pack(fill="x", padx=14, pady=(2, 4))
        name_box = ctk.CTkFrame(fields, fg_color="transparent")
        name_box.pack(side="left", padx=(0, 8))
        self._label(name_box, tr("chat_ai_name_label"), 11, color=C["muted"]).pack(anchor="w")
        self.ai_name = self._entry(name_box, tr("chat_name_ph"), width=200, height=34)
        self.ai_name.pack(anchor="w")
        creator_box = ctk.CTkFrame(fields, fg_color="transparent")
        creator_box.pack(side="left", padx=(0, 8))
        self._label(creator_box, tr("chat_ai_creator_label"), 11,
                    color=C["muted"]).pack(anchor="w")
        self.ai_creator = self._entry(creator_box, tr("chat_creator_ph"), width=230, height=34)
        self.ai_creator.pack(anchor="w")

        actions = ctk.CTkFrame(ctrl, fg_color="transparent")
        actions.pack(fill="x", padx=14, pady=(0, 4))
        self._btn(actions, tr("chat_gen_identity"), self._gen_identity).pack(
            side="left", padx=(0, 6))
        self._btn(actions, tr("chat_test_identity"), self._test_identity).pack(
            side="left", padx=6)
        self.adv_toggle_btn = self._btn(actions, tr("chat_advanced_show"),
                                        self._toggle_advanced, kind="ghost", height=34)
        self.adv_toggle_btn.pack(side="right", padx=4)

        for w in (self.ai_name, self.ai_creator):
            w.bind("<FocusOut>", lambda *_args: self._save_chat_identity())
            w.bind("<Return>", lambda *_args: self._save_chat_identity())

        self.adv_frame = ctk.CTkFrame(ctrl, fg_color="transparent")
        self._label(self.adv_frame, tr("chat_system_prompt"), 12,
                    color=C["muted"]).pack(anchor="w")
        self._label(self.adv_frame, tr("chat_system_prompt_hint"), 11,
                    color=C["muted"], wraplength=760, justify="left").pack(anchor="w")
        self.system_prompt = ctk.CTkTextbox(self.adv_frame, height=64,
                                            fg_color=C["card_alt"], text_color=C["text"],
                                            corner_radius=10, font=_font(12))
        self.system_prompt.pack(fill="x", pady=4)
        self.system_prompt.insert("1.0", DEFAULT_SYSTEM_PROMPT)
        self.system_prompt.bind("<FocusOut>", lambda *_args: self._save_chat_identity())

        sliders = ctk.CTkFrame(self.adv_frame, fg_color="transparent")
        sliders.pack(fill="x", pady=(2, 8))

        def slider_block(parent, label, var, frm, to, fmt, width=150):
            box = ctk.CTkFrame(parent, fg_color="transparent")
            box.pack(side="left", padx=(0, 16))
            self._label(box, label, 12, color=C["text"]).pack(anchor="w")
            value_lab = self._label(box, "", 11, color=C["muted"])
            value_lab.pack(anchor="w")

            def upd(_v=None):
                value_lab.configure(text=fmt(var.get()))

            ctk.CTkSlider(box, from_=frm, to=to, variable=var, width=width,
                          progress_color=C["accent"], button_color=C["accent"],
                          button_hover_color=C["accent_hover"],
                          command=lambda _v: upd()).pack(anchor="w")
            upd()
            return box

        slider_block(sliders, tr("chat_temperature"), self.temp_var, 0.0, 1.5,
                     lambda v: f"{v:.2f}")
        slider_block(sliders, tr("chat_top_p"), self.topp_var, 0.1, 1.0,
                     lambda v: f"{v:.2f}")
        slider_block(sliders, tr("chat_max_tokens"), self.maxtok_var, 64, 2048,
                     lambda v: tr("chat_tokens_value", n=int(v)))
        self._apply_advanced_visibility()

        # ---- conversation ----
        self.chat_scroll = ctk.CTkScrollableFrame(page, fg_color="transparent")
        self.chat_scroll.grid(row=3, column=0, sticky="nsew", padx=28, pady=6)
        self._chat_empty = None
        self._render_chat_history()

        # ---- aperçu image ----
        self.img_bar = ctk.CTkFrame(page, fg_color="transparent")
        self.img_bar.grid(row=4, column=0, sticky="ew", padx=28)
        self.img_preview = ctk.CTkLabel(self.img_bar, text="")
        self.img_preview.pack(side="left", padx=(0, 8))
        self.img_name = self._label(self.img_bar, "", 12, color=C["muted"])
        self.img_name.pack(side="left")
        self._btn(self.img_bar, "✕", self._clear_image, kind="ghost",
                  width=40, height=30).pack(side="left", padx=8)
        self.img_bar.grid_remove()

        # ---- saisie ----
        bottom = ctk.CTkFrame(page, fg_color="transparent")
        bottom.grid(row=5, column=0, sticky="ew", padx=28, pady=(4, 6))
        bottom.grid_columnconfigure(0, weight=1)
        self.msg_entry = self._entry(bottom, tr("chat_placeholder"), height=44,
                                     corner_radius=12)
        self.msg_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.msg_entry.bind("<Return>", lambda *_args: self._send_chat())
        self._btn(bottom, "🖼️", self._pick_image, width=48, height=44,
                  corner_radius=12).grid(row=0, column=1, padx=3)
        self.send_btn = self._btn(bottom, tr("chat_send"), self._send_chat,
                                  kind="primary", width=120, height=44, corner_radius=12,
                                  font=_font(14, "bold"))
        self.send_btn.grid(row=0, column=2, padx=3)

        tools = ctk.CTkFrame(page, fg_color="transparent")
        tools.grid(row=6, column=0, sticky="ew", padx=28, pady=(0, 14))
        self._btn(tools, tr("chat_save"), self._save_chat).pack(side="left", padx=(0, 6))
        self._btn(tools, tr("chat_new"), lambda: self._clear_chat(confirm=True)).pack(
            side="left", padx=6)
        self._btn(tools, tr("chat_import"), self._import_jsonl).pack(side="left", padx=6)
        self.chat_status = self._label(tools, "", 12, color=C["muted"])
        self.chat_status.pack(side="left", padx=12)
        return page

    def _apply_advanced_visibility(self):
        try:
            if self._advanced_visible:
                self.adv_frame.pack(fill="x", padx=14, pady=(0, 10))
                self.adv_toggle_btn.configure(text=tr("chat_advanced_hide"))
            else:
                self.adv_frame.pack_forget()
                self.adv_toggle_btn.configure(text=tr("chat_advanced_show"))
        except Exception:
            pass

    def _toggle_advanced(self):
        self._advanced_visible = not self._advanced_visible
        self._apply_advanced_visibility()

    def _show_chat_empty(self):
        self._chat_empty = ctk.CTkFrame(self.chat_scroll, fg_color="transparent")
        self._chat_empty.pack(pady=50)
        self._label(self._chat_empty, tr("chat_empty_title"), 18, "bold").pack()
        self._label(self._chat_empty, tr("chat_empty_sub"), 13, color=C["muted"],
                    wraplength=520, justify="center").pack(pady=(4, 0))

    def _render_chat_history(self):
        if not hasattr(self, "chat_scroll"):
            return
        for w in self.chat_scroll.winfo_children():
            try:
                w.destroy()
            except Exception:
                pass
        self._chat_empty = None
        if not self.chat_history:
            self._show_chat_empty()
            return
        for msg in self.chat_history:
            self._add_bubble(msg.get("role", "assistant"), msg.get("content", ""))

    def _add_bubble(self, role: str, text: str, image_path: str | None = None):
        if self._chat_empty is not None and self._chat_empty.winfo_exists():
            try:
                self._chat_empty.destroy()
            except Exception:
                pass
            self._chat_empty = None
        mine = (role == "user")
        wrap = ctk.CTkFrame(self.chat_scroll, fg_color="transparent")
        wrap.pack(fill="x", padx=4, pady=4)
        bubble = ctk.CTkFrame(wrap,
                              fg_color=C["user_bubble"] if mine else C["ia_bubble"],
                              corner_radius=14)
        bubble.pack(side="right" if mine else "left", padx=6)
        if mine:
            who = tr("chat_you")
        else:
            name = self.ai_name.get().strip() if hasattr(self, "ai_name") else ""
            who = tr("chat_assistant", name=name or "IA")
        self._label(bubble, who, 11, "bold",
                    color=C["user_text"] if mine else C["muted"]).pack(
            anchor="w", padx=12, pady=(8, 0))
        if image_path and os.path.isfile(image_path):
            try:
                pil = Image.open(image_path).convert("RGB")
                pil.thumbnail((260, 260))
                cimg = ctk.CTkImage(light_image=pil, dark_image=pil, size=pil.size)
                ctk.CTkLabel(bubble, text="", image=cimg).pack(padx=12, pady=6)
                bubble._imgref = cimg  # type: ignore[attr-defined]
            except Exception:
                self._label(bubble, f"🖼️ {os.path.basename(image_path)}", 12,
                            color=C["user_text"] if mine else C["text"]).pack(
                    anchor="w", padx=12)
        is_error = (not mine) and (text or "").lstrip().startswith(("❌", "⚠️"))
        self._label(bubble, text or "…", 14,
                    color=(C["danger"] if is_error else
                           (C["user_text"] if mine else C["ia_text"])),
                    wraplength=640, justify="left", anchor="w").pack(
            anchor="w", padx=12, pady=(2, 10))
        try:
            self.chat_scroll._parent_canvas.yview_moveto(1.0)
        except Exception:
            pass

    # ----- images -----
    def _set_image(self, path: str | None):
        self._current_image = path
        if not path:
            self._current_thumb = None
            self.img_preview.configure(text="", image=None)
            self.img_name.configure(text="")
            self.img_bar.grid_remove()
            return
        try:
            pil = Image.open(path).convert("RGB")
            pil.thumbnail((120, 120))
            self._current_thumb = ctk.CTkImage(light_image=pil, dark_image=pil, size=pil.size)
            self.img_preview.configure(text="", image=self._current_thumb)
        except Exception:
            self.img_preview.configure(text="🖼️", image=None)
        self.img_name.configure(text=os.path.basename(path))
        self.img_bar.grid()

    def _pick_image(self):
        p = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), (tr("filetype_all"), "*.*")])
        if p:
            self._set_image(p)

    def _clear_image(self):
        self._set_image(None)

    # ----- envoi -----
    def _gen_kwargs(self):
        return {"temperature": float(self.temp_var.get()),
                "top_p": float(self.topp_var.get()),
                "max_new_tokens": int(self.maxtok_var.get())}

    def _send_chat(self):
        if self._chat_busy:
            return
        message = self.msg_entry.get().strip()
        img = self._current_image
        if not message and not img:
            return
        if STATE.get("engine") is None:
            messagebox.showwarning(tr("chat_need_model_title"), tr("chat_need_model_msg"))
            return
        if not message and img:
            message = tr("chat_image_prompt")
        self.msg_entry.delete(0, "end")
        self._add_bubble("user", message, img)
        hist_text = (f"[Image: {os.path.basename(img)}] " if img else "") + message
        self.chat_history.append({"role": "user", "content": hist_text})
        history_for_model = self.chat_history[:-1]
        name = self.ai_name.get().strip()
        creator = self.ai_creator.get().strip()
        system = self.system_prompt.get("1.0", "end").strip()
        gen = self._gen_kwargs()
        img_list = [img] if img else None
        self._clear_image()
        self._chat_busy = True
        generation = self._chat_generation
        self.send_btn.configure(state="disabled", text="…")
        self.chat_status.configure(text=tr("chat_generating"), text_color=C["muted"])

        def work():
            return predict(message, history_for_model, system, name, creator,
                           img_list, **gen)

        def done(resp):
            self._chat_busy = False
            try:
                self.send_btn.configure(state="normal", text=tr("chat_send"))
            except Exception:
                pass
            # Une conversation effacée ou un projet changé pendant la génération :
            # on ignore la réponse tardive.
            if generation != self._chat_generation:
                return
            if isinstance(resp, str) and resp.lstrip().startswith(("❌", "⚠️")):
                # Ne jamais polluer l'historique d'entraînement avec une erreur.
                self._add_bubble("assistant", resp)
                first = resp.strip().splitlines()[0] if resp.strip() else "❌"
                self.chat_status.configure(text=first[:160], text_color=C["danger"])
                return
            self.chat_history.append({"role": "assistant", "content": resp})
            self._add_bubble("assistant", resp)
            self.chat_status.configure(text="", text_color=C["muted"])

        self._run_bg(work, done)

    def _save_chat(self):
        if not self.chat_history:
            self.chat_status.configure(text=tr("chat_nothing_to_save"),
                                       text_color=C["warning"])
            return
        msg = save_conversation_for_training(self.chat_history, self._dataset_path())
        self.chat_status.configure(text=msg, text_color=C["success"])
        self._refresh_dataset_count()

    def _clear_chat(self, confirm: bool = False):
        if confirm and not messagebox.askyesno(tr("chat_clear_confirm_title"),
                                               tr("chat_clear_confirm")):
            return
        self._chat_generation += 1
        self.chat_history = []
        self._render_chat_history()
        try:
            self.chat_status.configure(text="", text_color=C["muted"])
        except Exception:
            pass

    def _import_jsonl(self):
        p = filedialog.askopenfilename(filetypes=[("JSONL", "*.jsonl")])
        if not p:
            return

        class _F:
            def __init__(self, name):
                self.name = name

        msg = import_jsonl_file(_F(p), self._dataset_path())
        self.chat_status.configure(text=msg, text_color=C["success"])
        self._refresh_dataset_count()

    def _gen_identity(self):
        msg = generate_identity_examples(self.ai_name.get(), self.ai_creator.get(),
                                         self._dataset_path(), 3)
        self.chat_status.configure(text=msg, text_color=C["success"])
        self._refresh_dataset_count()

    def _test_identity(self):
        if self._chat_busy:
            return
        if STATE.get("engine") is None:
            messagebox.showwarning(tr("chat_need_model_title"), tr("chat_need_model_msg"))
            return
        name = self.ai_name.get().strip() or "IA"
        questions = [tr("chat_test_q_who"), tr("chat_test_q_creator"), tr("chat_test_q_qwen")]
        system = self.system_prompt.get("1.0", "end").strip()
        creator = self.ai_creator.get().strip()
        gen = self._gen_kwargs()
        self._chat_busy = True
        generation = self._chat_generation
        self.chat_status.configure(text=tr("chat_test_running"), text_color=C["muted"])

        def work():
            outs = []
            for q in questions:
                r = predict(q, [], system, name, creator, None, **gen)
                outs.append((q, r))
            return outs

        def done(pairs):
            self._chat_busy = False
            if generation != self._chat_generation:
                return
            if isinstance(pairs, str):
                self.chat_status.configure(text=pairs[:160], text_color=C["danger"])
                return
            for q, r in pairs:
                self._add_bubble("user", f"🧪 {q}")
                self._add_bubble("assistant", r)
            self.chat_status.configure(text=tr("chat_test_done"), text_color=C["success"])

        self._run_bg(work, done)
    # ================================================================ DATASET
    def _dataset_path(self) -> str:
        try:
            if hasattr(self, "dataset_path"):
                p = self.dataset_path.get().strip()
                if p:
                    return p
        except Exception:
            pass
        return DEFAULT_DATASET_PATH

    def _dataset_filter_label(self) -> str:
        if self.ds_filter_key == "chat":
            return tr("dataset_filter_chat")
        if self.ds_filter_key == "identity":
            return tr("dataset_filter_identity")
        return tr("dataset_filter_all")

    def _dataset_filter_changed(self, label: str):
        if label == tr("dataset_filter_chat"):
            self.ds_filter_key = "chat"
        elif label == tr("dataset_filter_identity"):
            self.ds_filter_key = "identity"
        else:
            self.ds_filter_key = "all"
        self._refresh_dataset()

    def _build_dataset(self):
        page = ctk.CTkFrame(self.content, fg_color=C["bg"])
        self._header(page, tr("dataset_title"), tr("dataset_subtitle"))

        top = self._card(page)
        top.pack(fill="x", padx=28, pady=6)
        self._label(top, tr("dataset_path_label"), 12, color=C["muted"]).pack(
            anchor="w", padx=14, pady=(10, 0))
        self._label(top, tr("dataset_file_hint"), 11, color=C["muted"]).pack(
            anchor="w", padx=14)
        r = ctk.CTkFrame(top, fg_color="transparent")
        r.pack(fill="x", padx=14, pady=6)
        self.dataset_path = self._entry(r, tr("dataset_file_ph"), height=34)
        self.dataset_path.insert(0, DEFAULT_DATASET_PATH)
        self.dataset_path.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._btn(r, tr("btn_browse"), self._browse_dataset,
                  width=110, height=34).pack(side="left", padx=(0, 6))
        self._btn(r, "↻", self._refresh_dataset, width=40, height=34).pack(side="left")

        filt = ctk.CTkFrame(top, fg_color="transparent")
        filt.pack(fill="x", padx=14, pady=(0, 6))
        self.ds_filter_menu = self._option(
            filt, [tr("dataset_filter_all"), tr("dataset_filter_chat"),
                   tr("dataset_filter_identity")],
            command=self._dataset_filter_changed, width=160)
        self.ds_filter_menu.set(self._dataset_filter_label())
        self.ds_filter_menu.pack(side="left", padx=(0, 8))
        self.ds_search_entry = self._entry(filt, tr("dataset_search_ph"),
                                           width=260, height=32)
        self.ds_search_entry.pack(side="left", padx=(0, 8))
        self.ds_search_entry.bind("<KeyRelease>", lambda *_args: self._refresh_dataset())
        self.ds_count = self._label(filt, "", 12, color=C["muted"])
        self.ds_count.pack(side="left", padx=8)

        acts = ctk.CTkFrame(top, fg_color="transparent")
        acts.pack(fill="x", padx=14, pady=(0, 12))
        self._btn(acts, tr("dataset_import"), self._dataset_import).pack(side="left", padx=(0, 6))
        self._btn(acts, tr("dataset_cleanup"), self._dataset_cleanup).pack(side="left", padx=6)
        self._btn(acts, tr("dataset_clear"), self._dataset_clear,
                  kind="danger").pack(side="right")

        self.ds_list = ctk.CTkScrollableFrame(page, fg_color="transparent")
        self.ds_list.pack(fill="both", expand=True, padx=28, pady=6)

        self.ds_status = self._label(page, tr("dataset_help"), 12, color=C["muted"])
        self.ds_status.pack(fill="x", padx=28, pady=(0, 12))
        return page

    def _browse_dataset(self):
        p = filedialog.askopenfilename(
            filetypes=[("JSONL", "*.jsonl"), (tr("filetype_all"), "*.*")])
        if p:
            self._set_entry(self.dataset_path, p)
            self._refresh_dataset()

    def _refresh_dataset_count(self):
        try:
            st = dataset_stats(self._dataset_path())
            if hasattr(self, "ds_count"):
                self.ds_count.configure(text=tr("dataset_count", total=st["total"],
                                                chat=st["conversations"],
                                                identity=st["identity"]))
        except Exception:
            pass

    def _refresh_dataset(self):
        if not hasattr(self, "ds_list"):
            return
        for w in self.ds_list.winfo_children():
            try:
                w.destroy()
            except Exception:
                pass
        path = self._dataset_path()
        pairs = read_dataset_entries_with_index(path)
        st = dataset_stats(path)
        self._refresh_dataset_count()

        # filtre type
        if self.ds_filter_key == "chat":
            pairs = [(i, e) for i, e in pairs if e.get("tag") != "identity"]
        elif self.ds_filter_key == "identity":
            pairs = [(i, e) for i, e in pairs if e.get("tag") == "identity"]

        # recherche
        q = self.ds_search_entry.get().strip().lower()
        if q:
            pairs = [(i, e) for i, e in pairs
                     if q in json.dumps(e, ensure_ascii=False).lower()]

        if not pairs:
            if st["total"] == 0:
                msg = tr("dataset_empty")
            else:
                msg = tr("dataset_no_result")
            self._label(self.ds_list, msg, 13, color=C["muted"]).pack(pady=30)
            return

        # les plus récents en haut, 200 max
        for line_no, entry in reversed(pairs[-200:]):
            row = ctk.CTkFrame(self.ds_list, fg_color=C["card"], corner_radius=10,
                               border_width=1, border_color=C["border"])
            row.pack(fill="x", padx=2, pady=4)
            self._label(row, entry_summary(entry, line_no + 1, lang=self.lang_var.get()),
                        12, wraplength=780, justify="left", anchor="w").pack(
                side="left", fill="x", expand=True, padx=12, pady=8)
            self._btn(row, "✕", lambda i=line_no: self._dataset_delete_one(i),
                      kind="ghost", width=36, height=30).pack(side="right", padx=8)

    def _dataset_delete_one(self, line_no: int):
        path = self._dataset_path()
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            if not (0 <= line_no < len(lines)):
                raise IndexError
            del lines[line_no]
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(lines)
            self.ds_status.configure(
                text=tr("dataset_deleted", index=line_no + 1), text_color=C["success"])
        except Exception as e:
            self.ds_status.configure(text=f"❌ {e}", text_color=C["danger"])
        self._refresh_dataset()

    def _dataset_import(self):
        p = filedialog.askopenfilename(filetypes=[("JSONL", "*.jsonl")])
        if not p:
            return

        class _F:
            def __init__(self, name):
                self.name = name

        self.ds_status.configure(text=import_jsonl_file(_F(p), self._dataset_path()),
                                 text_color=C["success"])
        self._refresh_dataset()

    def _dataset_cleanup(self):
        self.ds_status.configure(text=remove_old_identity_examples(self._dataset_path()),
                                 text_color=C["success"])
        self._refresh_dataset()

    def _dataset_clear(self):
        name = project_name(get_active_slug()) or "IA"
        if not messagebox.askyesno(tr("dataset_clear_confirm_title"),
                                   tr("dataset_clear_confirm", name=name)):
            return
        try:
            open(self._dataset_path(), "w", encoding="utf-8").close()
            self.ds_status.configure(text=tr("dataset_cleared"), text_color=C["success"])
        except OSError as e:
            self.ds_status.configure(text=f"❌ {e}", text_color=C["danger"])
        self._refresh_dataset()

    # ================================================================ TRAIN
    def _build_train(self):
        page = ctk.CTkFrame(self.content, fg_color=C["bg"])
        body = ctk.CTkScrollableFrame(page, fg_color=C["bg"])
        body.pack(fill="both", expand=True)
        self._header(body, tr("train_title"), tr("train_subtitle"))
        self._label(body, tr("train_warning"), 12, color=C["warning"],
                    wraplength=880, justify="left").pack(anchor="w", padx=28)
        self.train_project_label = self._label(body, "", 13, "bold", color=C["accent"])
        self.train_project_label.pack(anchor="w", padx=28, pady=(2, 0))

        card = self._card(body)
        card.pack(fill="x", padx=28, pady=10)

        self._label(card, tr("train_section_model"), 14, "bold").pack(
            anchor="w", padx=16, pady=(14, 4))
        self._label(card, tr("train_base_label"), 12, color=C["muted"]).pack(anchor="w", padx=16)
        self.train_base = self._entry(card, tr("train_base_ph"), height=34)
        self.train_base.insert(0, DEFAULT_BASE_MODEL_ID)
        self.train_base.pack(fill="x", padx=16, pady=4)
        self.train_base.bind("<FocusOut>", lambda *_args: self._sync_train_vision())
        self.train_base.bind("<Return>", lambda *_args: self._sync_train_vision())

        self._label(card, tr("train_dataset_label"), 12, color=C["muted"]).pack(anchor="w", padx=16)
        self._label(card, tr("train_dataset_hint"), 11, color=C["muted"]).pack(anchor="w", padx=16)
        ds_row = ctk.CTkFrame(card, fg_color="transparent")
        ds_row.pack(fill="x", padx=16, pady=4)
        self.train_dataset = self._entry(ds_row, "")
        self.train_dataset.insert(0, DEFAULT_DATASET_PATH)
        self.train_dataset.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._btn(ds_row, tr("btn_browse"), self._browse_train_dataset,
                  width=110, height=34).pack(side="left")
        self.train_vision = self._check(card, tr("train_vision"),
                                        ctk.BooleanVar(value=False))
        self.train_vision.pack(anchor="w", padx=16, pady=4)
        self._label(card, tr("train_vision_auto"), 11, color=C["muted"]).pack(anchor="w", padx=16)

        self._label(card, tr("train_section_identity"), 14, "bold").pack(
            anchor="w", padx=16, pady=(12, 4))
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=4)
        self.train_name = self._entry(row, tr("train_name_ph"), width=240, height=34)
        self.train_name.pack(side="left", padx=(0, 8))
        self.train_desc = self._entry(row, tr("train_desc_ph"))
        self.train_desc.pack(side="left", fill="x", expand=True)

        cont = ctk.CTkFrame(card, fg_color="transparent")
        cont.pack(fill="x", padx=16, pady=4)
        self._label(cont, tr("train_continue_label"), 12, color=C["muted"]).pack(
            side="left", padx=(0, 8))
        self.train_continue = self._option(cont, [tr("no_parent_choice")], width=340)
        self.train_continue.set(tr("no_parent_choice"))
        self.train_continue.pack(side="left")
        self._btn(cont, "↻", self._refresh_library_widgets, width=40).pack(side="left", padx=6)

        self._label(card, tr("train_section_lora"), 14, "bold").pack(
            anchor="w", padx=16, pady=(12, 2))
        prm = ctk.CTkFrame(card, fg_color="transparent")
        prm.pack(fill="x", padx=12, pady=4)
        for col in range(4):
            prm.grid_columnconfigure(col, weight=1)
        self.lora_r = self._mini_grid(prm, 0, 0, "8", tr("train_lora_r"))
        self.lora_alpha = self._mini_grid(prm, 0, 1, "16", tr("train_lora_alpha"))
        self.lora_drop = self._mini_grid(prm, 0, 2, "0.05", tr("train_lora_dropout"))
        self.lora_targets = self._mini_grid(prm, 0, 3, "q_proj,v_proj",
                                            tr("train_lora_targets"))
        self.lr = self._mini_grid(prm, 1, 0, "0.0002", tr("train_lora_lr"))
        self.batch = self._mini_grid(prm, 1, 1, "1", tr("train_lora_batch"))
        self.accum = self._mini_grid(prm, 1, 2, "8", tr("train_lora_accum"))
        self.epochs = self._mini_grid(prm, 1, 3, "3", tr("train_lora_epochs"))
        self._label(card, tr("train_lora_targets_hint"), 11, color=C["muted"]).pack(
            anchor="w", padx=16, pady=(0, 4))

        btns = ctk.CTkFrame(card, fg_color="transparent")
        btns.pack(fill="x", padx=16, pady=10)
        self.train_btn = self._btn(btns, tr("train_start"), self._start_training,
                                   kind="primary", height=40, font=_font(14, "bold"))
        self.train_btn.pack(side="left", padx=(0, 8))
        self._btn(btns, tr("train_stop"), self._stop_training,
                  kind="danger", height=40).pack(side="left", padx=(0, 8))
        self._btn(btns, tr("train_upgrade"), self._upgrade_ai_packages,
                  height=40).pack(side="left")

        self._label(card, tr("train_log_title"), 13, "bold").pack(
            anchor="w", padx=16, pady=(4, 2))
        self.train_log = ctk.CTkTextbox(card, height=230, fg_color=C["card_alt"],
                                        text_color=C["text"], corner_radius=10,
                                        font=_font(12))
        self.train_log.pack(fill="x", padx=16, pady=(0, 16))
        self._set_text(self.train_log, tr("train_log_placeholder"))
        return page

    def _mini(self, parent, value, label, width=84):
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.pack(side="left", padx=4)
        self._label(box, label, 11, color=C["muted"]).pack(anchor="w")
        e = self._entry(box, "", width=width, height=32)
        e.insert(0, value)
        e.pack()
        return e

    def _mini_grid(self, parent, row, col, value, label):
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.grid(row=row, column=col, sticky="ew", padx=4, pady=2)
        self._label(box, label, 11, color=C["muted"]).pack(anchor="w")
        e = self._entry(box, "", height=32)
        e.insert(0, value)
        e.pack(fill="x")
        return e

    def _browse_train_dataset(self):
        p = filedialog.askopenfilename(filetypes=[("JSONL", "*.jsonl")])
        if p:
            self._set_entry(self.train_dataset, p)

    def _sync_train_vision(self):
        try:
            if is_vision_model_id(self.train_base.get().strip()):
                self.train_vision.select()
            else:
                self.train_vision.deselect()
        except Exception:
            pass

    def _start_training(self):
        if not self.train_name.get().strip():
            messagebox.showwarning(tr("train_name_required_title"),
                                   tr("train_name_required_msg"))
            return
        if not self.train_base.get().strip():
            messagebox.showwarning(tr("train_base_required_title"),
                                   tr("train_base_required_msg"))
            return
        dataset = self.train_dataset.get().strip() or self._dataset_path()
        try:
            if dataset_stats(dataset)["total"] == 0:
                messagebox.showwarning(tr("train_dataset_empty_title"),
                                       tr("train_dataset_empty_msg"))
                return
        except Exception:
            pass
        # Libère la VRAM du chat avant l'entraînement.
        try:
            unload_current_model()
        except Exception:
            pass
        self.train_btn.configure(state="disabled", text=tr("train_running"))
        self._set_text(self.train_log, tr("train_starting"))
        cont = self.train_continue.get()
        if cont not in (NO_PARENT_CHOICE,) and cont == tr("no_parent_choice"):
            cont = NO_PARENT_CHOICE
        args = dict(base_model_id=self.train_base.get().strip(),
                    dataset_path=dataset,
                    ai_name=self.train_name.get().strip(),
                    ai_description=self.train_desc.get().strip(),
                    continue_from=cont,
                    lora_r=self.lora_r.get(), lora_alpha=self.lora_alpha.get(),
                    lora_dropout=self.lora_drop.get(),
                    target_modules_str=self.lora_targets.get(),
                    learning_rate=self.lr.get(), batch_size=self.batch.get(),
                    grad_accum=self.accum.get(),
                    stop_method="Nombre d'époques (recommandé)",
                    num_epochs=self.epochs.get(), max_steps=100,
                    is_vision=bool(self.train_vision.get()),
                    project=get_active_slug())

        def work():
            last = ""
            try:
                for chunk in run_training(**args):
                    last = chunk
                    self.after(0, lambda c=chunk: self._set_text(self.train_log, c))
            except Exception as e:
                last = tr("train_unexpected", err=e)
            return last

        def done(msg):
            self._set_text(self.train_log, msg)
            self.train_btn.configure(state="normal", text=tr("train_start"))
            self._refresh_library_widgets()
            self._refresh_home()

        self._run_bg(work, done)

    def _stop_training(self):
        self._set_text(self.train_log, request_stop("training"))

    def _upgrade_ai_packages(self):
        if not messagebox.askyesno(tr("train_upgrade_confirm_title"),
                                   tr("train_upgrade_confirm")):
            return
        self._set_text(self.train_log, tr("train_upgrade_running"))

        def work():
            last = ""
            for chunk in upgrade_ai_packages():
                last = chunk
                self.after(0, lambda c=chunk: self._set_text(self.train_log, c))
            return last

        self._run_bg(work, lambda m: self._set_text(self.train_log, m))

    # ================================================================ LIBRARY
    def _library_filter_label(self) -> str:
        if self.lib_filter_key == "project":
            return tr("library_filter_project")
        if self.lib_filter_key == "vision":
            return tr("library_filter_vision")
        return tr("library_filter_all")

    def _library_filter_changed(self, label: str):
        if label == tr("library_filter_project"):
            self.lib_filter_key = "project"
        elif label == tr("library_filter_vision"):
            self.lib_filter_key = "vision"
        else:
            self.lib_filter_key = "all"
        self._refresh_library_widgets()

    def _build_library(self):
        page = ctk.CTkFrame(self.content, fg_color=C["bg"])
        self._header(page, tr("library_title"), tr("library_subtitle"))

        bar = self._card(page)
        bar.pack(fill="x", padx=28, pady=6)
        row = ctk.CTkFrame(bar, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=10)
        self._btn(row, tr("btn_refresh"), self._refresh_library_widgets).pack(
            side="left", padx=(0, 8))
        self.lib_search_entry = self._entry(row, tr("library_search_ph"),
                                            width=240, height=34)
        self.lib_search_entry.pack(side="left", padx=(0, 8))
        self.lib_search_entry.bind("<KeyRelease>",
                                   lambda *_args: self._refresh_library_widgets())
        self.lib_filter_menu = self._option(
            row, [tr("library_filter_all"), tr("library_filter_project"),
                  tr("library_filter_vision")],
            command=self._library_filter_changed, width=170)
        self.lib_filter_menu.set(self._library_filter_label())
        self.lib_filter_menu.pack(side="left", padx=(0, 8))
        self.lib_count = self._label(row, "", 12, color=C["muted"])
        self.lib_count.pack(side="left", padx=8)

        self.lib_list = ctk.CTkScrollableFrame(page, fg_color="transparent")
        self.lib_list.pack(fill="both", expand=True, padx=28, pady=6)
        self.lib_status = self._label(page, "", 12, color=C["muted"])
        self.lib_status.pack(fill="x", padx=28, pady=(0, 12))
        return page

    def _refresh_library_widgets(self):
        names = list_library_ais()
        # --- dropdowns modèle / entraînement : conserver la sélection ---
        try:
            placeholder = tr("no_library_choice")
            choices = [placeholder] + names
            cur = self.hf_library.get()
            if cur == NO_LIBRARY_CHOICE:
                cur = placeholder
            self.hf_library.configure(values=choices)
            self.hf_library.set(cur if cur in choices else placeholder)
        except Exception:
            pass
        try:
            placeholder = tr("no_parent_choice")
            choices = [placeholder] + names
            cur = self.train_continue.get()
            if cur == NO_PARENT_CHOICE:
                cur = placeholder
            self.train_continue.configure(values=choices)
            self.train_continue.set(cur if cur in choices else placeholder)
        except Exception:
            pass
        # --- export : ne jamais réinitialiser la sélection ---
        try:
            vals = names or ["—"]
            cur = self.export_ai.get()
            self.export_ai.configure(values=vals)
            if cur not in vals:
                cur = vals[0]
            self.export_ai.set(cur)
            self._update_export_vision_badge()
        except Exception:
            pass

        # --- liste filtrée ---
        try:
            for w in self.lib_list.winfo_children():
                w.destroy()
            active = get_active_slug()
            project_names = set(list_project_versions(active)) if active else set()
            q = self.lib_search_entry.get().strip().lower()
            shown = []
            for n in names:
                m = load_ai_metadata(n) or {}
                if self.lib_filter_key == "project" and n not in project_names:
                    continue
                if self.lib_filter_key == "vision":
                    try:
                        if not detect_ai_is_vision(n)[0]:
                            continue
                    except Exception:
                        continue
                if q:
                    hay = " ".join([n, str(m.get("base_model") or ""),
                                    str(m.get("description") or "")]).lower()
                    if q not in hay:
                        continue
                shown.append((n, m))
            if hasattr(self, "lib_count"):
                self.lib_count.configure(text=tr("library_count", count=len(shown)))
            if not names:
                self._label(self.lib_list, tr("library_empty"), 13,
                            color=C["muted"]).pack(pady=30)
                return
            if not shown:
                self._label(self.lib_list, tr("library_empty_filter"), 13,
                            color=C["muted"]).pack(pady=30)
                return
            for n, m in shown:
                card = self._card(self.lib_list)
                card.pack(fill="x", padx=2, pady=6)
                top = ctk.CTkFrame(card, fg_color="transparent")
                top.pack(fill="x", padx=14, pady=(12, 2))
                self._label(top, f"🤖  {n}", 16, "bold").pack(side="left")
                if m.get("is_vision"):
                    self._label(top, tr("library_vision_badge"), 11,
                                color=C["accent"]).pack(side="left", padx=8)
                if m.get("project"):
                    self._label(top, tr("library_project_badge",
                                        name=project_name(m.get("project"))),
                                11, color=C["accent"]).pack(side="left", padx=8)
                self._label(card,
                            tr("library_meta",
                               base=(m.get("base_model") or "?"),
                               parent=(m.get("parent") or "—"),
                               examples=m.get("trained_on_examples", "?"),
                               size=folder_size_mb(os.path.join(LIBRARY_DIR, n))),
                            12, color=C["muted"], wraplength=800, justify="left").pack(
                    anchor="w", padx=14)
                if m.get("description"):
                    self._label(card, m.get("description") or "", 12,
                                wraplength=800, justify="left").pack(
                        anchor="w", padx=14, pady=(0, 4))
                btns = ctk.CTkFrame(card, fg_color="transparent")
                btns.pack(fill="x", padx=14, pady=(4, 12))
                self._btn(btns, tr("library_load"), lambda nn=n: self._lib_load(nn),
                          kind="primary").pack(side="left", padx=(0, 6))
                self._btn(btns, tr("library_open_folder"),
                          lambda nn=n: self._open_library_folder(nn)).pack(side="left", padx=6)
                self._btn(btns, tr("library_delete"), lambda nn=n: self._lib_delete(nn),
                          kind="ghost").pack(side="left", padx=6)
        except Exception:
            pass

    def _open_library_folder(self, name: str):
        try:
            path = os.path.join(LIBRARY_DIR, name)
            if sys.platform == "win32":
                os.startfile(path)  # noqa: S606 -- chemin interne fixe
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception:
            try:
                self.lib_status.configure(text=tr("library_open_folder_failed"),
                                          text_color=C["danger"])
            except Exception:
                pass

    def _lib_load(self, name: str):
        self.lib_status.configure(text=tr("library_loading", name=name),
                                  text_color=C["muted"])

        def done(m):
            ok = isinstance(m, str) and "✅" in m
            self.lib_status.configure(
                text=m if isinstance(m, str) else str(m),
                text_color=C["success"] if ok else C["danger"])
            self._refresh_model_badge()
            self._refresh_home()
            if ok:
                self.show_page("chat")

        self._run_bg(lambda: load_ai_from_library(name), done)

    def _lib_delete(self, name: str):
        if not messagebox.askyesno(tr("library_delete_title"),
                                   tr("library_delete_msg", name=name)):
            return
        try:
            msg = delete_ai_from_library(name)
        except Exception as e:  # noqa: BLE001
            msg = f"❌ {e}"
        ok = msg.lstrip().startswith(("🗑️", "✅"))
        self.lib_status.configure(text=msg,
                                  text_color=C["success"] if ok else C["danger"])
        self._refresh_library_widgets()
        self._refresh_home()
    # ================================================================ EXPORT
    def _build_export(self):
        page = ctk.CTkFrame(self.content, fg_color=C["bg"])
        body = ctk.CTkScrollableFrame(page, fg_color=C["bg"])
        body.pack(fill="both", expand=True)
        self._header(body, tr("export_title"),
                     f"{tr('export_subtitle')}  ·  {GGUF_OUTPUT_DIR}")

        card = self._card(body)
        card.pack(fill="x", padx=28, pady=8)
        r = ctk.CTkFrame(card, fg_color="transparent")
        r.pack(fill="x", padx=16, pady=12)
        self._label(r, tr("export_ai_label"), 12, color=C["muted"]).pack(
            side="left", padx=(0, 8))
        self.export_ai = self._option(r, ["—"], width=260,
                                      command=lambda _v: self._update_export_vision_badge())
        self.export_ai.set("—")
        self.export_ai.pack(side="left")
        self._btn(r, "↻", self._refresh_library_widgets, width=40).pack(side="left", padx=6)

        self.export_vision_badge = ctk.CTkFrame(card, fg_color=C["card_alt"], corner_radius=10)
        self.export_vision_badge.pack(fill="x", padx=16, pady=(0, 6))
        self.export_vision_text = self._label(
            self.export_vision_badge, tr("export_badge_select"), 12,
            color=C["muted"], wraplength=780, justify="left", anchor="w")
        self.export_vision_text.pack(fill="x", padx=12, pady=8)

        self._label(card, tr("export_name_label"), 12, color=C["muted"]).pack(
            anchor="w", padx=16)
        self.export_name = self._entry(card, tr("export_name_ph"), height=34)
        self.export_name.pack(fill="x", padx=16, pady=4)
        self._label(card, tr("export_desc_label"), 12, color=C["muted"]).pack(
            anchor="w", padx=16)
        self.export_desc = self._entry(card, tr("export_desc_ph"), height=34)
        self.export_desc.pack(fill="x", padx=16, pady=4)

        self._label(card, tr("export_formats_label"), 12, color=C["muted"]).pack(
            anchor="w", padx=16, pady=(8, 0))
        self._label(card, tr("export_formats_hint"), 11, color=C["muted"],
                    wraplength=760, justify="left").pack(anchor="w", padx=16)
        fr = ctk.CTkFrame(card, fg_color="transparent")
        fr.pack(fill="x", padx=16, pady=8)
        self.fmt_vars: dict[str, ctk.BooleanVar] = {}
        for f in ["Q4_K_M", "Q5_K_M", "Q8_0", "F16", "BF16"]:
            v = ctk.BooleanVar(value=(f == "Q4_K_M"))
            self.fmt_vars[f] = v
            self._check(fr, f, v).pack(side="left", padx=6)

        mmr = ctk.CTkFrame(card, fg_color="transparent")
        mmr.pack(fill="x", padx=16, pady=(0, 8))
        self._label(mmr, tr("export_mmproj_label"), 12, color=C["muted"]).pack(
            side="left", padx=(0, 8))
        self.mmproj_quant = self._option(
            mmr, [tr("mmproj_f16"), tr("mmproj_q8"), tr("mmproj_tq2")], width=280)
        self.mmproj_quant.set(tr("mmproj_f16"))
        self.mmproj_quant.pack(side="left")

        b = ctk.CTkFrame(card, fg_color="transparent")
        b.pack(fill="x", padx=16, pady=8)
        self.export_btn = self._btn(b, tr("export_start"), self._start_export,
                                    kind="primary", height=40,
                                    font=_font(14, "bold"))
        self.export_btn.pack(side="left", padx=(0, 8))
        self._btn(b, tr("export_stop"), lambda: self._set_text(
            self.export_log, request_stop("export")), kind="danger",
            width=50, height=40).pack(side="left", padx=4)
        self._btn(b, tr("export_tools"), self._build_mm,
                  height=40).pack(side="left", padx=4)

        self._label(card, tr("export_log_title"), 13, "bold").pack(
            anchor="w", padx=16, pady=(4, 2))
        self.export_log = ctk.CTkTextbox(card, height=240, fg_color=C["card_alt"],
                                         text_color=C["text"], corner_radius=10,
                                         font=_font(12))
        self.export_log.pack(fill="x", padx=16, pady=(0, 16))
        return page

    def _update_export_vision_badge(self):
        try:
            name = self.export_ai.get()
            if not name or name == "—":
                self.export_vision_text.configure(text=tr("export_badge_select"),
                                                  text_color=C["muted"])
                return
            is_vis, src = detect_ai_is_vision(name)
            source_map = {
                "métadonnées": tr("source_metadata"),
                "config de l'adapter": tr("source_adapter"),
            }
            source = source_map.get(src, tr("source_unknown"))
            meta = load_ai_metadata(name)
            base = (meta.get("base_model") or "?").split("/")[-1]
            if is_vis:
                self.export_vision_text.configure(
                    text=tr("export_badge_vision", base=base, source=source),
                    text_color=C["accent"])
            else:
                self.export_vision_text.configure(
                    text=tr("export_badge_text", base=base, source=source),
                    text_color=C["muted"])
        except Exception:
            pass

    def _start_export(self):
        name = self.export_ai.get()
        if not name or name == "—":
            messagebox.showwarning(tr("export_choose_ai_title"),
                                   tr("export_choose_ai_msg"))
            return
        fmts = [f for f, v in self.fmt_vars.items() if v.get()]
        if not fmts:
            messagebox.showwarning(tr("export_no_format_title"),
                                   tr("export_no_format_msg"))
            return
        self.export_btn.configure(state="disabled", text=tr("export_running"))
        self._set_text(self.export_log, tr("export_running"))
        dn, dd = self.export_name.get().strip(), self.export_desc.get().strip()
        mmq_label = self.mmproj_quant.get()
        if mmq_label.startswith("TQ2_0"):
            mmq = "TQ2_0"
        elif mmq_label.startswith("Q8_0"):
            mmq = "Q8_0"
        else:
            mmq = "F16"

        def work():
            return export_gguf("📚 IA de ma bibliothèque", name, "", fmts, dn, dd,
                               progress=None, mmproj_quant=mmq)

        def done(msg):
            self._set_text(self.export_log, msg)
            self.export_btn.configure(state="normal", text=tr("export_start"))
            success = "Fichiers générés" in (msg or "")
            if success:
                self._open_export_folder()
                try:
                    if load_settings().get("export_notification", True):
                        messagebox.showinfo(tr("export_done_title"),
                                            tr("export_done_msg"))
                except Exception:
                    pass

        self._run_bg(work, done)

    @staticmethod
    def _open_export_folder():
        try:
            os.makedirs(GGUF_OUTPUT_DIR, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(GGUF_OUTPUT_DIR)  # noqa: S606 -- chemin interne fixe
            elif sys.platform == "darwin":
                subprocess.Popen(["open", GGUF_OUTPUT_DIR])
            else:
                subprocess.Popen(["xdg-open", GGUF_OUTPUT_DIR])
        except Exception:
            pass

    def _build_mm(self):
        self._set_text(self.export_log, "🔧 Compilation des outils vision…")
        self._run_bg(build_llama_multimodal_tools,
                     lambda m: self._set_text(self.export_log, m))

    # ================================================================ TUTORIEL
    def _maybe_show_tutorial(self):
        """Affiche le guide interactif au tout premier démarrage."""
        try:
            if not load_settings().get("tutorial_seen"):
                self._show_tutorial(first_run=True)
        except Exception:
            pass

    def _show_tutorial(self, first_run: bool = False):
        """Ouvre (ou relance) le tutoriel interactif en fenêtre modale."""
        current = getattr(self, "_tutorial_window", None)
        if current is not None:
            try:
                if current.winfo_exists():
                    current.deiconify()
                    current.lift()
                    current.focus_force()
                    return
            except Exception:
                pass
            self._tutorial_window = None

        dlg = ctk.CTkToplevel(self)
        self._tutorial_window = dlg
        self._tutorial_first_run = first_run
        self._tutorial_step = 0
        dlg.title(tr("tutorial_window_title"))
        dlg.configure(fg_color=C["bg"])
        dlg.grid_columnconfigure(0, weight=0)
        dlg.grid_columnconfigure(1, weight=1)
        dlg.grid_rowconfigure(0, weight=1)
        dlg.minsize(860, 570)
        try:
            dlg.iconbitmap(os.path.join(APP_DIR, "icon.ico"))
        except Exception:
            pass
        dlg.transient(self)

        width, height = 940, 640
        self.update_idletasks()
        x = self.winfo_rootx() + max(0, (self.winfo_width() - width) // 2)
        y = self.winfo_rooty() + max(0, (self.winfo_height() - height) // 2)
        dlg.geometry(f"{width}x{height}+{x}+{y}")

        steps = [("👋", tr("tutorial_welcome_short"),
                  tr("tutorial_s0_title"), tr("tutorial_s0_body"))]

        def nav_short(key: str) -> str:
            text = tr("settings_title") if key == "settings" else tr(f"nav_{key}")
            return text.split("  ", 1)[-1].strip()

        sections = [
            ("home", "🏠"),
            ("chat", "💬"),
            ("dataset", "📊"),
            ("train", "🎓"),
            ("library", "📚"),
            ("modele", "⚙️"),
            ("export", "📦"),
            ("settings", "⚙️"),
        ]
        for idx, (key, icon) in enumerate(sections, start=1):
            steps.append((icon, nav_short(key),
                          tr(f"tutorial_s{idx}_title"),
                          tr(f"tutorial_s{idx}_body")))
        steps.append(("🚀", tr("tutorial_ready_short"),
                      tr("tutorial_s9_title"), tr("tutorial_s9_body")))
        self._tutorial_steps = steps

        # ---------- rail de navigation ----------
        rail = ctk.CTkFrame(dlg, width=238, corner_radius=0, fg_color=C["sidebar"])
        rail.grid(row=0, column=0, sticky="nsew")
        rail.grid_propagate(False)

        brand = ctk.CTkFrame(rail, fg_color="transparent")
        brand.pack(fill="x", padx=18, pady=(20, 14))
        ctk.CTkLabel(brand, text="E", width=36, height=36, corner_radius=10,
                     fg_color=C["accent"], text_color=C["accent_text"],
                     font=_font(19, "bold")).pack(side="left", padx=(0, 9))
        btxt = ctk.CTkFrame(brand, fg_color="transparent")
        btxt.pack(side="left", fill="x", expand=True)
        self._label(btxt, tr("app_title"), 14, "bold").pack(anchor="w")
        self._label(btxt, tr("tutorial_window_title"), 11, color=C["muted"]).pack(anchor="w")

        navbox = ctk.CTkFrame(rail, fg_color="transparent")
        navbox.pack(fill="both", expand=True, padx=10, pady=(0, 12))
        self._tutorial_nav_buttons = []
        for idx, (_icon, short, _title, _body) in enumerate(steps):
            btn = ctk.CTkButton(
                navbox, text=f"{idx + 1:02d}   {short}", anchor="w", height=32,
                corner_radius=8, fg_color="transparent", hover_color=C["card_alt"],
                text_color=C["muted"], font=_font(12),
                command=lambda i=idx: self._tutorial_show_step(i))
            btn.pack(fill="x", pady=1)
            self._tutorial_nav_buttons.append(btn)

        # ---------- contenu ----------
        right = ctk.CTkFrame(dlg, fg_color=C["bg"], corner_radius=0)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(right, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=30, pady=(22, 0))
        badge = tr("tutorial_first_badge") if first_run else tr("tutorial_replay_badge")
        self._label(top, badge, 10, "bold", color=C["accent"]).pack(side="left")
        self._tutorial_counter = self._label(top, "", 11, color=C["muted"])
        self._tutorial_counter.pack(side="left", padx=(12, 0))
        self._btn(top, "✕", self._close_tutorial, kind="ghost",
                  width=34, height=30).pack(side="right")

        content = ctk.CTkFrame(right, fg_color="transparent")
        content.grid(row=1, column=0, sticky="nsew", padx=30, pady=(18, 10))
        self._tutorial_icon = self._label(content, "", 42)
        self._tutorial_icon.pack(anchor="w")
        self._tutorial_title = self._label(content, "", 23, "bold", wraplength=560,
                                            justify="left")
        self._tutorial_title.pack(anchor="w", pady=(10, 8))
        self._tutorial_body = self._label(content, "", 14, color=C["text"],
                                           justify="left", anchor="w", wraplength=560)
        self._tutorial_body.pack(fill="x", anchor="w")
        self._tutorial_tip_card = ctk.CTkFrame(content, fg_color=C["nav_active"],
                                                corner_radius=10)
        self._tutorial_tip = self._label(self._tutorial_tip_card, "", 13,
                                          color=C["nav_active_text"], justify="left",
                                          anchor="w", wraplength=520)
        self._tutorial_tip.pack(fill="x", padx=14, pady=12)

        footer = ctk.CTkFrame(right, fg_color="transparent")
        footer.grid(row=2, column=0, sticky="ew", padx=30, pady=(0, 22))
        skip_text = tr("tutorial_skip") if first_run else tr("tutorial_close")
        self._btn(footer, skip_text, self._close_tutorial, kind="ghost").pack(side="left")
        nav = ctk.CTkFrame(footer, fg_color="transparent")
        nav.pack(side="right")
        self._tutorial_back_btn = self._btn(
            nav, tr("tutorial_back"),
            lambda: self._tutorial_show_step(self._tutorial_step - 1), width=125)
        self._tutorial_back_btn.pack(side="left", padx=(0, 8))
        self._tutorial_next_btn = self._btn(
            nav, tr("tutorial_next"), self._tutorial_next, kind="primary", width=145)
        self._tutorial_next_btn.pack(side="left")

        dlg.protocol("WM_DELETE_WINDOW", self._close_tutorial)
        dlg.bind("<Escape>", lambda _e: self._close_tutorial())
        dlg.bind("<Right>", lambda _e: self._tutorial_next())
        dlg.bind("<Left>", lambda _e: self._tutorial_show_step(self._tutorial_step - 1))
        self._tutorial_show_step(0)
        dlg.after(120, lambda: self._focus_tutorial(dlg))

    @staticmethod
    def _focus_tutorial(dlg):
        try:
            dlg.grab_set()
            dlg.lift()
            dlg.focus_force()
        except Exception:
            pass

    def _tutorial_show_step(self, index: int):
        steps = getattr(self, "_tutorial_steps", [])
        if not steps:
            return
        index = max(0, min(int(index), len(steps) - 1))
        self._tutorial_step = index
        icon, _short, title, body = steps[index]
        if "\n\n💡" in body:
            main_text, tip_text = body.split("\n\n💡", 1)
            tip_text = "💡" + tip_text
        else:
            main_text, tip_text = body, ""
        try:
            self._tutorial_icon.configure(text=icon)
            self._tutorial_title.configure(text=title)
            self._tutorial_body.configure(text=main_text)
            if tip_text:
                self._tutorial_tip.configure(text=tip_text)
                self._tutorial_tip_card.pack(fill="x", pady=(16, 0))
            else:
                self._tutorial_tip.configure(text="")
                self._tutorial_tip_card.pack_forget()
            self._tutorial_counter.configure(
                text=tr("tutorial_step_counter", current=index + 1, total=len(steps)))
            self._tutorial_back_btn.configure(state="normal" if index > 0 else "disabled")
            self._tutorial_next_btn.configure(
                text=tr("tutorial_finish") if index == len(steps) - 1
                else tr("tutorial_next"))
            for i, btn in enumerate(self._tutorial_nav_buttons):
                active = (i == index)
                btn.configure(
                    fg_color=C["nav_active"] if active else "transparent",
                    text_color=C["nav_active_text"] if active else C["muted"])
        except Exception:
            pass

    def _tutorial_next(self):
        if self._tutorial_step >= len(getattr(self, "_tutorial_steps", [])) - 1:
            self._close_tutorial()
        else:
            self._tutorial_show_step(self._tutorial_step + 1)

    def _close_tutorial(self):
        dlg = getattr(self, "_tutorial_window", None)
        first_run = getattr(self, "_tutorial_first_run", False)
        self._tutorial_window = None
        if dlg is not None:
            try:
                dlg.grab_release()
            except Exception:
                pass
            try:
                dlg.destroy()
            except Exception:
                pass
        if first_run:
            try:
                set_setting("tutorial_seen", True)
            except Exception:
                pass

    # ================================================================ PARAMÈTRES
    def _build_settings(self):
        page = ctk.CTkFrame(self.content, fg_color=C["bg"])
        body = ctk.CTkScrollableFrame(page, fg_color=C["bg"])
        body.pack(fill="both", expand=True)
        self._header(body, tr("settings_title"), tr("settings_subtitle"))
        self.settings_status = self._label(body, "", 12, color=C["success"])
        self.settings_status.pack(anchor="w", padx=28, pady=(0, 2))

        # --- Apparence ---
        card = self._card(body)
        card.pack(fill="x", padx=28, pady=6)
        self._label(card, tr("settings_appearance"), 14, "bold").pack(
            anchor="w", padx=16, pady=(16, 4))
        theme_frame = ctk.CTkFrame(card, fg_color="transparent")
        theme_frame.pack(fill="x", padx=16, pady=(0, 4))
        self._radio(theme_frame, tr("settings_theme_light"), self.theme_var, "light",
                    self._apply_theme).pack(side="left", padx=(0, 24))
        self._radio(theme_frame, tr("settings_theme_dark"), self.theme_var, "dark",
                    self._apply_theme).pack(side="left")
        self._label(card, tr("settings_theme_hint"), 11, color=C["muted"]).pack(
            anchor="w", padx=16, pady=(0, 14))

        # --- Langue ---
        self._label(card, tr("settings_language"), 14, "bold").pack(
            anchor="w", padx=16, pady=(6, 4))
        lang_frame = ctk.CTkFrame(card, fg_color="transparent")
        lang_frame.pack(fill="x", padx=16, pady=(0, 4))
        self._radio(lang_frame, tr("settings_lang_fr"), self.lang_var, "fr",
                    self._apply_language).pack(side="left", padx=(0, 24))
        self._radio(lang_frame, tr("settings_lang_en"), self.lang_var, "en",
                    self._apply_language).pack(side="left")
        self._label(card, tr("settings_language_hint"), 11, color=C["muted"]).pack(
            anchor="w", padx=16, pady=(0, 14))

        # --- Notifications ---
        self._label(card, tr("settings_notifications"), 14, "bold").pack(
            anchor="w", padx=16, pady=(6, 4))
        notify_frame = ctk.CTkFrame(card, fg_color="transparent")
        notify_frame.pack(fill="x", padx=16, pady=(0, 4))
        self._check(notify_frame, tr("settings_notify_export"), self.notify_var,
                    command=self._save_notifications).pack(side="left")
        self._label(card, tr("settings_notify_hint"), 11, color=C["muted"]).pack(
            anchor="w", padx=16, pady=(0, 14))

        # --- Modèle préféré ---
        self._label(card, tr("settings_preferred_model"), 14, "bold").pack(
            anchor="w", padx=16, pady=(6, 2))
        self._label(card, tr("settings_preferred_model_hint"), 11, color=C["muted"],
                    wraplength=760, justify="left").pack(anchor="w", padx=16)
        pref_frame = ctk.CTkFrame(card, fg_color="transparent")
        pref_frame.pack(fill="x", padx=16, pady=(4, 4))
        self.pref_model_entry = self._entry(pref_frame, tr("settings_preferred_model_ph"),
                                            height=34)
        self.pref_model_entry.insert(0, load_settings().get("preferred_model", ""))
        self.pref_model_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.pref_model_entry.bind("<KeyRelease>",
                                   lambda *_args: self._save_preferred_model(apply=False))
        self.pref_model_entry.bind("<FocusOut>",
                                   lambda *_args: self._save_preferred_model(apply=True))
        self.pref_model_entry.bind("<Return>",
                                   lambda *_args: self._save_preferred_model(apply=True))
        self._btn(pref_frame, "💾", lambda: self._save_preferred_model(apply=True),
                  kind="primary", width=44, height=34).pack(side="left")
        self.pref_model_status = self._label(card, "", 12, color=C["success"])
        self.pref_model_status.pack(anchor="w", padx=16, pady=(0, 16))

        # --- Aide & tutoriel ---
        help_card = self._card(body)
        help_card.pack(fill="x", padx=28, pady=6)
        self._label(help_card, tr("settings_tutorial_title"), 14, "bold").pack(
            anchor="w", padx=16, pady=(14, 4))
        self._label(help_card, tr("settings_tutorial_text"), 12, color=C["muted"],
                    wraplength=760, justify="left").pack(anchor="w", padx=16)
        self._btn(help_card, tr("tutorial_reopen"),
                  lambda: self._show_tutorial(first_run=False),
                  kind="primary").pack(anchor="w", padx=16, pady=(10, 14))

        # --- À propos ---
        about = self._card(body)
        about.pack(fill="x", padx=28, pady=6)
        self._label(about, tr("settings_about"), 14, "bold").pack(
            anchor="w", padx=16, pady=(14, 4))
        self._label(about, tr("settings_about_text"), 12, color=C["muted"],
                    justify="left").pack(anchor="w", padx=16)
        self._label(about, tr("settings_version_line", version=APP_VERSION), 11,
                    color=C["muted"]).pack(anchor="w", padx=16, pady=(6, 8))
        folders = ctk.CTkFrame(about, fg_color="transparent")
        folders.pack(fill="x", padx=16, pady=(0, 14))
        self._btn(folders, tr("settings_open_data"),
                  lambda: self._open_folder(os.path.join(ROOT_DIR, "data"))).pack(
            side="left", padx=(0, 6))
        self._btn(folders, tr("settings_open_library"),
                  lambda: self._open_folder(LIBRARY_DIR)).pack(side="left", padx=6)
        self._btn(folders, tr("settings_open_exports"),
                  lambda: self._open_folder(GGUF_OUTPUT_DIR)).pack(side="left", padx=6)
        return page

    def _save_notifications(self):
        try:
            set_setting("export_notification", bool(self.notify_var.get()))
        except Exception:
            pass

    def _apply_theme(self):
        """Change le thème (light/dark) et reconstruit l'UI."""
        new_theme = self.theme_var.get()
        set_setting("theme", new_theme)
        try:
            ctk.set_appearance_mode(new_theme)
        except Exception:
            pass
        self._rebuild_ui(tr("toast_theme"))

    def _apply_language(self):
        """Change la langue et reconstruit l'UI avec les nouveaux textes."""
        set_setting("language", self.lang_var.get())
        self._rebuild_ui(tr("toast_language"))
        # Les messages dynamiques étaient dans l'ancienne langue : on les vide.
        for attr in ("chat_status", "lib_status", "pref_model_status"):
            try:
                getattr(self, attr).configure(text="")
            except Exception:
                pass
        try:
            self.ds_status.configure(text=tr("dataset_help"), text_color=C["muted"])
        except Exception:
            pass

    def _save_preferred_model(self, apply=True):
        if not hasattr(self, "pref_model_entry"):
            return
        try:
            set_setting("preferred_model", self.pref_model_entry.get().strip())
            if hasattr(self, "pref_model_status"):
                self.pref_model_status.configure(text=tr("settings_saved"),
                                                 text_color=C["success"])
        except Exception:
            pass
        if apply:
            self._apply_preferred_model()

    def _apply_preferred_model(self):
        """Pré-remplit les champs « modèle de base » (Modèle + Entraînement)
        avec le modèle préféré des paramètres, et synchronise la case vision."""
        try:
            pref = (load_settings().get("preferred_model") or "").strip()
            if not pref:
                return
            is_vis = is_vision_model_id(pref)
            if hasattr(self, "hf_base"):
                self._set_entry(self.hf_base, pref)
                if hasattr(self, "hf_vision"):
                    self.hf_vision.select() if is_vis else self.hf_vision.deselect()
                self._update_vision_indicator(sync_checkbox=False)
            if hasattr(self, "train_base"):
                self._set_entry(self.train_base, pref)
                if hasattr(self, "train_vision"):
                    self.train_vision.select() if is_vis else self.train_vision.deselect()
        except Exception:
            pass

    @staticmethod
    def _open_folder(path: str):
        try:
            os.makedirs(path, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(path)  # noqa: S606 -- chemin interne fixe
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception:
            pass

    # ================================================================ REBUILD UI
    def _snapshot_ui(self) -> dict:
        def entry(name):
            return self._entry_value(getattr(self, name, None))

        def label(name):
            return self._label_value(getattr(self, name, None))

        def text(name):
            return self._text_value(getattr(self, name, None))

        return {
            "page": getattr(self, "_current_page", "home"),
            "chat_history": [dict(m) for m in self.chat_history],
            "current_image": self._current_image,
            "advanced": self._advanced_visible,
            "ds_filter": self.ds_filter_key,
            "ds_search": entry("ds_search_entry"),
            "lib_filter": self.lib_filter_key,
            "lib_search": entry("lib_search_entry"),
            "engine": self.engine_var.get(),
            "theme": self.theme_var.get(),
            "lang": self.lang_var.get(),
            "notify": bool(self.notify_var.get()),
            "temp": self.temp_var.get(),
            "topp": self.topp_var.get(),
            "maxtok": self.maxtok_var.get(),
            "ai_name": entry("ai_name"),
            "ai_creator": entry("ai_creator"),
            "system_prompt": text("system_prompt"),
            "hf_base": entry("hf_base"),
            "hf_adapter": entry("hf_adapter"),
            "hf_library": entry("hf_library"),
            "hf_vision": bool(self.hf_vision.get()) if hasattr(self, "hf_vision") else False,
            "hf_use_adapter": (bool(self.hf_use_adapter.get())
                               if hasattr(self, "hf_use_adapter") else True),
            "gguf_path": entry("gguf_path"),
            "gguf_mmproj": entry("gguf_mmproj"),
            "gguf_ctx": entry("gguf_ctx"),
            "gguf_layers": entry("gguf_layers"),
            "model_status": text("model_status"),
            "train_base": entry("train_base"),
            "train_dataset": entry("train_dataset"),
            "train_name": entry("train_name"),
            "train_desc": entry("train_desc"),
            "train_continue": entry("train_continue"),
            "train_vision": (bool(self.train_vision.get())
                             if hasattr(self, "train_vision") else False),
            "lora_r": entry("lora_r"),
            "lora_alpha": entry("lora_alpha"),
            "lora_drop": entry("lora_drop"),
            "lora_targets": entry("lora_targets"),
            "lr": entry("lr"),
            "batch": entry("batch"),
            "accum": entry("accum"),
            "epochs": entry("epochs"),
            "train_log": text("train_log"),
            "dataset_path": entry("dataset_path"),
            "export_ai": entry("export_ai"),
            "export_name": entry("export_name"),
            "export_desc": entry("export_desc"),
            "export_fmts": {k: bool(v.get()) for k, v in self.fmt_vars.items()},
            "mmproj_quant": entry("mmproj_quant"),
            "export_log": text("export_log"),
            "pref_model": entry("pref_model_entry"),
            "chat_status": label("chat_status"),
            "ds_status": label("ds_status"),
            "lib_status": label("lib_status"),
            "pref_model_status": label("pref_model_status"),
            "settings_status": label("settings_status"),
        }

    def _restore_ui(self, s: dict):
        self.chat_history = s.get("chat_history", [])
        self._current_image = s.get("current_image")
        self._advanced_visible = bool(s.get("advanced", False))
        self.ds_filter_key = s.get("ds_filter", "all")
        self.lib_filter_key = s.get("lib_filter", "all")
        self.engine_var.set(s.get("engine", "hf"))
        self.theme_var.set(s.get("theme", load_settings().get("theme", "light")))
        self.lang_var.set(s.get("lang", load_settings().get("language", "fr")))
        self.notify_var.set(bool(s.get("notify", True)))
        self.temp_var.set(s.get("temp", 0.7))
        self.topp_var.set(s.get("topp", 0.9))
        self.maxtok_var.set(s.get("maxtok", 512))

        for attr, key in (
            ("ai_name", "ai_name"), ("ai_creator", "ai_creator"),
            ("hf_base", "hf_base"), ("hf_adapter", "hf_adapter"),
            ("gguf_path", "gguf_path"), ("gguf_mmproj", "gguf_mmproj"),
            ("gguf_ctx", "gguf_ctx"), ("gguf_layers", "gguf_layers"),
            ("dataset_path", "dataset_path"),
            ("ds_search_entry", "ds_search"), ("lib_search_entry", "lib_search"),
            ("train_base", "train_base"), ("train_dataset", "train_dataset"),
            ("train_name", "train_name"), ("train_desc", "train_desc"),
            ("lora_r", "lora_r"), ("lora_alpha", "lora_alpha"),
            ("lora_drop", "lora_drop"), ("lora_targets", "lora_targets"),
            ("lr", "lr"), ("batch", "batch"), ("accum", "accum"),
            ("epochs", "epochs"), ("export_name", "export_name"),
            ("export_desc", "export_desc"), ("pref_model_entry", "pref_model"),
        ):
            if hasattr(self, attr):
                self._set_entry(getattr(self, attr), s.get(key, ""))
        if hasattr(self, "system_prompt"):
            self._set_text(self.system_prompt, s.get("system_prompt", DEFAULT_SYSTEM_PROMPT))

        if hasattr(self, "hf_vision"):
            self.hf_vision.select() if s.get("hf_vision") else self.hf_vision.deselect()
        if hasattr(self, "hf_use_adapter"):
            self.hf_use_adapter.select() if s.get("hf_use_adapter") else self.hf_use_adapter.deselect()
        if hasattr(self, "train_vision"):
            self.train_vision.select() if s.get("train_vision") else self.train_vision.deselect()

        # Peuple les menus de la bibliothèque avant de restaurer les sélections.
        try:
            self._refresh_library_widgets()
        except Exception:
            pass
        try:
            placeholder = tr("no_library_choice")
            val = s.get("hf_library") or placeholder
            if val == NO_LIBRARY_CHOICE:
                val = placeholder
            vals = list(self.hf_library.cget("values") or [])
            self.hf_library.set(val if val in vals else placeholder)
        except Exception:
            pass
        try:
            placeholder = tr("no_parent_choice")
            val = s.get("train_continue") or placeholder
            if val == NO_PARENT_CHOICE:
                val = placeholder
            vals = list(self.train_continue.cget("values") or [])
            self.train_continue.set(val if val in vals else placeholder)
        except Exception:
            pass
        try:
            vals = list(self.export_ai.cget("values") or ["—"])
            val = s.get("export_ai") or (vals[0] if vals else "—")
            self.export_ai.set(val if val in vals else (vals[0] if vals else "—"))
            self._update_export_vision_badge()
        except Exception:
            pass
        try:
            vals = list(self.mmproj_quant.cget("values") or [])
            val = s.get("mmproj_quant") or tr("mmproj_f16")
            self.mmproj_quant.set(val if val in vals else tr("mmproj_f16"))
        except Exception:
            pass

        for f, v in (s.get("export_fmts") or {}).items():
            try:
                self.fmt_vars[f].set(bool(v))
            except Exception:
                pass
        try:
            self.ds_filter_menu.set(self._dataset_filter_label())
        except Exception:
            pass
        try:
            self.lib_filter_menu.set(self._library_filter_label())
        except Exception:
            pass
        try:
            self._toggle_engine()
        except Exception:
            pass
        try:
            self._update_vision_indicator(sync_checkbox=False)
        except Exception:
            pass

        # Textes des zones de log / état.
        for attr, key in (("model_status", "model_status"), ("train_log", "train_log"),
                          ("export_log", "export_log")):
            if hasattr(self, attr):
                self._set_text(getattr(self, attr), s.get(key, ""))
        for attr, key in (("chat_status", "chat_status"), ("ds_status", "ds_status"),
                          ("lib_status", "lib_status"),
                          ("pref_model_status", "pref_model_status")):
            if hasattr(self, attr):
                try:
                    getattr(self, attr).configure(text=s.get(key, ""))
                except Exception:
                    pass

        # Image jointe + conversation.
        if self._current_image and os.path.isfile(self._current_image):
            self._set_image(self._current_image)
        else:
            self._current_image = None
        try:
            self._render_chat_history()
            self._apply_advanced_visibility()
        except Exception:
            pass

        # Libellés projet + compteurs (sans écraser les chemins restaurés).
        try:
            self._sync_project_labels()
            self._refresh_dataset_count()
            self._refresh_model_badge()
        except Exception:
            pass

        # Affiche la page d'origine puis restaure le toast éventuel.
        try:
            self.show_page(s.get("page", "home"))
        except Exception:
            pass
        if hasattr(self, "settings_status"):
            try:
                self.settings_status.configure(text=s.get("settings_status", ""))
            except Exception:
                pass

    def _rebuild_ui(self, toast: str = ""):
        """Reconstruit toute l'interface (thème/langue) en conservant l'état."""
        state = self._snapshot_ui()
        global C
        C = get_active_theme()
        try:
            self.title(tr("app_title"))
            self.configure(fg_color=C["bg"])
        except Exception:
            pass
        for child in self.winfo_children():
            try:
                child.destroy()
            except Exception:
                pass
        self._pages = {}
        self._nav_btns = {}
        self._build_layout()
        self._restore_ui(state)
        if toast:
            try:
                self.settings_status.configure(text=toast, text_color=C["success"])
            except Exception:
                pass


def main():
    try:
        import multiprocessing
        multiprocessing.freeze_support()
    except Exception:
        pass
    app = EntraineurIA()
    app.mainloop()


if __name__ == "__main__":
    main()
