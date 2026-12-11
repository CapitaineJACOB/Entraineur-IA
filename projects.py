"""
Entraîneur IA — Instances d'IA ("projets").
=======================================================
Chaque projet = une IA avec SON dataset, SON identité (nom/créateur) et
SON prompt système. Changer de projet change tout le contexte de l'app
(chat, dataset, entraînement) sans toucher aux autres projets.
Stocké dans projets.json à la racine (pas de dépendance lourde).
"""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime

try:
    from config import DATA_DIR, DEFAULT_DATASET_PATH, PROJECTS_FILE
except ImportError:  # repli si config.py absent
    _HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(_HERE, "data")
    DEFAULT_DATASET_PATH = os.path.join(DATA_DIR, "mes_conversations.jsonl")
    PROJECTS_FILE = os.path.join(_HERE, "projets.json")


def slugify(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text or "ia-sans-nom"


def _blank_store() -> dict:
    return {"active": None, "projets": {}}


def load_store() -> dict:
    try:
        if os.path.isfile(PROJECTS_FILE):
            with open(PROJECTS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("projets"), dict):
                return data
    except (OSError, ValueError):
        pass
    return _blank_store()


def save_store(store: dict) -> bool:
    try:
        os.makedirs(os.path.dirname(PROJECTS_FILE) or ".", exist_ok=True)
        with open(PROJECTS_FILE, "w", encoding="utf-8") as f:
            json.dump(store, f, ensure_ascii=False, indent=2)
        return True
    except OSError:
        return False


def list_projects() -> list[dict]:
    """Projets triés : actif d'abord, puis dernier utilisé."""
    store = load_store()
    items = []
    for slug, p in store.get("projets", {}).items():
        if not isinstance(p, dict):
            continue
        entry = {"slug": slug}
        entry.update(p)
        items.append(entry)
    active = store.get("active")
    # Tri stable : d'abord par dernier usage décroissant, puis l'actif en premier.
    items.sort(key=lambda p: p.get("last_used") or "", reverse=True)
    items.sort(key=lambda p: 0 if p["slug"] == active else 1)
    return items


def get_active_slug() -> str | None:
    return load_store().get("active")


def get_active_project() -> dict | None:
    store = load_store()
    slug = store.get("active")
    if slug and slug in store.get("projets", {}):
        entry = {"slug": slug}
        entry.update(store["projets"][slug])
        return entry
    return None


def set_active(slug: str) -> bool:
    store = load_store()
    if slug not in store.get("projets", {}):
        return False
    store["active"] = slug
    store["projets"][slug]["last_used"] = datetime.now().isoformat()
    return save_store(store)


def touch(slug: str) -> None:
    try:
        store = load_store()
        if slug in store.get("projets", {}):
            store["projets"][slug]["last_used"] = datetime.now().isoformat()
            save_store(store)
    except Exception:
        pass


def project_dataset_path(slug: str) -> str:
    return os.path.join(DATA_DIR, f"projet-{slug}.jsonl")


def project_prefix(slug: str) -> str:
    """Préfixe de version lisible pour un projet.

    « Nova IA » -> « Nova » ; « Nova Lite » -> « Nova_Lite » ;
    « Orion » -> « Orion ». Les mots IA/AI sont retirés pour éviter les
    collisions entre projets (« Nova » et « Nova Lite »).
    """
    base = (project_name(slug) or slug or "ia").strip()
    words = [w for w in re.split(r"[^A-Za-z0-9]+", base) if w]
    words = [w for w in words if w.lower() not in ("ia", "ai")]
    if not words:
        words = [re.sub(r"[^A-Za-z0-9]+", "", base) or "ia"]
    prefix = "_".join(words)
    return prefix or "ia"


def model_belongs_to_project(name: str, meta: dict | None, slug: str) -> bool:
    """Appartient-elle au projet ? Les métadonnées sont la source de vérité ;
    pour les anciennes IA sans métadonnées, on retombe sur le préfixe exact
    de version (ex : « Nova_V12 » mais pas « Nova_Lite_V17 »)."""
    if not slug:
        return False
    meta = meta or {}
    if meta.get("project"):
        return meta.get("project") == slug
    prefix = project_prefix(slug)
    return bool(re.match(rf"^{re.escape(prefix)}_V\d+$", name or "", re.IGNORECASE))


def list_project_versions(slug: str) -> list[str]:
    """Noms des IA de la bibliothèque rattachées au projet, plus récentes d'abord."""
    try:
        from core import list_library_ais, load_ai_metadata
    except ImportError:
        return []
    out = []
    for name in list_library_ais():
        try:
            meta = load_ai_metadata(name) or {}
        except Exception:
            meta = {}
        if model_belongs_to_project(name, meta, slug):
            out.append(name)
    return out


def create_project(name: str, ai_name: str = "", ai_creator: str = "") -> str | None:
    """Crée un projet avec dataset VIDE. Retourne le slug, ou None si échec."""
    name = (name or "").strip()
    if not name:
        return None
    store = load_store()
    slug = slugify(name)
    base, i = slug, 2
    while slug in store.get("projets", {}):
        slug = f"{base}-{i}"
        i += 1
    dataset = project_dataset_path(slug)
    try:
        os.makedirs(os.path.dirname(dataset) or ".", exist_ok=True)
        if not os.path.isfile(dataset):
            open(dataset, "w", encoding="utf-8").close()
    except OSError:
        return None
    # Par défaut, l'identité de l'IA reprend le nom du projet : les deux
    # champs du dialogue « Nouvelle IA » sont nom + créateur (pas projet + nom).
    store.setdefault("projets", {})[slug] = {
        "name": name,
        "dataset": dataset,
        "ai_name": (ai_name or name).strip(),
        "ai_creator": (ai_creator or "").strip(),
        "system_prompt": "",
        "created_at": datetime.now().isoformat(),
        "last_used": datetime.now().isoformat(),
    }
    store["active"] = slug
    store["schema_version"] = 2
    if not save_store(store):
        return None
    return slug


def update_project(slug: str, **fields) -> bool:
    store = load_store()
    if slug not in store.get("projets", {}):
        return False
    for k in ("name", "ai_name", "ai_creator", "system_prompt"):
        if k in fields and fields[k] is not None:
            store["projets"][slug][k] = fields[k]
    return save_store(store)


def delete_project(slug: str) -> tuple[bool, str]:
    """Supprime le projet + son dataset. Retourne (ok, message)."""
    store = load_store()
    projets = store.get("projets", {})
    if slug not in projets:
        return False, "Projet introuvable."
    if len(projets) <= 1:
        return False, "Impossible de supprimer le dernier projet."
    dataset = projets[slug].get("dataset", "")
    del projets[slug]
    if store.get("active") == slug:
        # Reprendre le projet le plus récemment utilisé (pas l'ordre d'insertion).
        store["active"] = max(
            projets.items(), key=lambda kv: (kv[1] or {}).get("last_used") or ""
        )[0]
    save_store(store)
    try:
        if dataset and os.path.isfile(dataset) and os.path.abspath(dataset).startswith(
                os.path.abspath(DATA_DIR)):
            os.remove(dataset)
    except OSError:
        pass
    return True, f"Projet supprimé."


def _repair_legacy_identity(store: dict) -> bool:
    """Corrige les projets créés avec l'ancien dialogue buggé : le créateur
    était enregistré comme nom d'IA. On ne touche qu'aux valeurs manifestement
    des noms de créateur, et on conserve le nom du projet comme nom d'IA."""
    changed = False
    for p in store.get("projets", {}).values():
        if not isinstance(p, dict):
            continue
        ai_name = (p.get("ai_name") or "").strip()
        project_name = (p.get("name") or "").strip()
        if not ai_name:
            # Ancien projet sans identité : reprend le nom du projet.
            if project_name:
                p["ai_name"] = project_name
                changed = True
            continue
        if (p.get("ai_creator") or "").strip():
            continue
        # L'ancien correctif ciblait un nom de créateur précis. Il est retiré
        # pour ne plus conserver cette ancienne marque dans le code.
    return changed


def ensure_migrated() -> dict | None:
    """Première exécution : crée un projet vierge « Mon IA ».
    Ne fait rien si projets.json existe déjà. Retourne le projet actif."""
    store = load_store()
    if store.get("projets"):
        repaired = _repair_legacy_identity(store)
        if store.get("active") not in store["projets"]:
            store["active"] = next(iter(store["projets"]))
            repaired = True
        if repaired:
            save_store(store)
        return get_active_project()
    slug = "mon-ia"
    dataset = project_dataset_path(slug)
    try:
        os.makedirs(os.path.dirname(dataset) or ".", exist_ok=True)
        if os.path.isfile(DEFAULT_DATASET_PATH):
            shutil.copyfile(DEFAULT_DATASET_PATH, dataset)
        else:
            open(dataset, "w", encoding="utf-8").close()
    except OSError:
        return None
    store["projets"][slug] = {
        "name": "Mon IA",
        "dataset": dataset,
        "ai_name": "Mon IA",
        "ai_creator": "l'équipe de développement",
        "system_prompt": "",
        "created_at": datetime.now().isoformat(),
        "last_used": datetime.now().isoformat(),
    }
    store["active"] = slug
    save_store(store)
    return get_active_project()


def project_name(slug: str | None) -> str:
    if not slug:
        return "—"
    p = load_store().get("projets", {}).get(slug)
    if isinstance(p, dict):
        return p.get("name") or slug
    return slug


def count_project_versions(slug: str) -> int:
    """Nombre d'IA entraînées rattachées au projet (metadata.project ou préfixe)."""
    return len(list_project_versions(slug))


def suggest_version_name(slug: str) -> str:
    """Prochain nom de version sans collision : <Prefixe>_V<N+1>."""
    try:
        from core import list_library_ais
        names = list_library_ais()
    except Exception:
        names = []
    prefix = project_prefix(slug)
    best = 0
    for name in names:
        m = re.match(rf"^{re.escape(prefix)}_V(\d+)$", name, re.IGNORECASE)
        if m:
            try:
                best = max(best, int(m.group(1)))
            except ValueError:
                pass
    return f"{prefix}_V{best + 1}"
