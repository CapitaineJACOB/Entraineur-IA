"""
Entraîneur IA — petits utilitaires partagés (Étape 1).
=======================================================
- infos GPU / VRAM pour le futur monitoring (Étape 2/3)
- lecture / aperçu du dataset .jsonl (base de la gestion visuelle)
- slugify, tailles de dossiers, état du modèle chargé
Aucune dépendance lourde : importable partout, même sans torch.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime


def ensure_stdio_utf8():
    """Verrouille stdout/stderr en UTF-8 dès le démarrage (avant d'importer
    torch/transformers !).

    Pourquoi : sous pythonw (lanceur .exe, pas de console), sys.stderr vaut
    None. À l'import, transformers crée son handler logging avec stream=None
    PUIS remplace sys.stderr par un devnull en cp1252. Au premier warning
    (ex : « torch_dtype is deprecated » pendant la fusion), l'écriture échoue,
    puis handleError() imprime la traceback — qui contient nos lignes source
    avec emojis (📚...) — vers ce stderr cp1252 : crash
    « 'charmap' codec can't encode... » qui MASQUE la vraie erreur.
    En forçant ici des flux UTF-8 (devnull si aucun), plus aucun print/log ne
    peut planter sur un emoji, et les warnings partent au devnull silencieusement.
    Ne lève jamais d'exception."""
    try:
        for _name in ("stdout", "stderr"):
            _stream = getattr(sys, _name, None)
            if _stream is None:
                try:
                    setattr(sys, _name, open(os.devnull, "w", encoding="utf-8"))
                except Exception:
                    pass
            else:
                try:
                    if hasattr(_stream, "reconfigure"):
                        _stream.reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass
        os.environ.setdefault("PYTHONUTF8", "1")
        os.environ.setdefault("PYTHONIOENCODING", "utf-8:replace")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Noms de dossiers sûrs
# ---------------------------------------------------------------------------
def slugify_ai_name(name: str) -> str:
    name = (name or "").strip()
    safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)
    safe = safe.strip("_")
    return safe or "ia-sans-nom"


# ---------------------------------------------------------------------------
# GPU / VRAM (monitoring)
# ---------------------------------------------------------------------------
def get_gpu_status() -> dict:
    """Retourne un dict simple, jamais d'exception (pour l'UI)."""
    info: dict = {
        "cuda_available": False,
        "device_name": "CPU",
        "vram_used_gb": 0.0,
        "vram_total_gb": 0.0,
        "vram_free_gb": 0.0,
    }
    try:
        import torch

        if torch.cuda.is_available():
            info["cuda_available"] = True
            try:
                info["device_name"] = torch.cuda.get_device_name(0)
            except Exception:
                info["device_name"] = "GPU CUDA"
            try:
                free_b, total_b = torch.cuda.mem_get_info()
                used_b = total_b - free_b
                info["vram_total_gb"] = round(total_b / 1e9, 2)
                info["vram_free_gb"] = round(free_b / 1e9, 2)
                info["vram_used_gb"] = round(used_b / 1e9, 2)
            except Exception:
                pass
    except Exception:
        pass
    return info


def format_gpu_line(gpu: dict | None = None, lang: str = "fr") -> str:
    gpu = gpu or get_gpu_status()
    if not gpu["cuda_available"]:
        return ("🖥️ CPU (no CUDA GPU detected)" if lang == "en"
                else "🖥️ CPU (pas de GPU CUDA détecté)")
    if lang == "en":
        return (
            f"🎮 {gpu['device_name']} — "
            f"VRAM {gpu['vram_used_gb']:.1f} / {gpu['vram_total_gb']:.1f} GB "
            f"(free: {gpu['vram_free_gb']:.1f} GB)"
        )
    return (
        f"🎮 {gpu['device_name']} — "
        f"VRAM {gpu['vram_used_gb']:.1f} / {gpu['vram_total_gb']:.1f} Go "
        f"(libre : {gpu['vram_free_gb']:.1f} Go)"
    )


# ---------------------------------------------------------------------------
# Dataset .jsonl : lecture sûre + aperçu
# ---------------------------------------------------------------------------
def read_dataset_entries(dataset_path: str, limit: int = 200) -> list[dict]:
    """Lit les `limit` dernières entrées (tolérant aux lignes cassées / encodage)."""
    entries = [entry for _idx, entry in read_dataset_entries_with_index(dataset_path, limit)]
    return entries


def read_dataset_entries_with_index(dataset_path: str, limit: int = 0) -> list[tuple[int, dict]]:
    """Comme read_dataset_entries, mais conserve l'index réel de la ligne.

    Indispensable pour supprimer le bon exemple quand un filtre ou une
    recherche est actif (l'index affiché n'est alors pas l'index fichier).
    """
    entries: list[tuple[int, dict]] = []
    if not dataset_path or not os.path.isfile(dataset_path):
        return entries
    try:
        with open(dataset_path, "r", encoding="utf-8", errors="replace") as f:
            for line_no, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append((line_no, json.loads(line)))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    if limit and len(entries) > limit:
        entries = entries[-limit:]
    return entries


def count_dataset_examples(dataset_path: str) -> int:
    if not dataset_path or not os.path.isfile(dataset_path):
        return 0
    try:
        with open(dataset_path, "r", encoding="utf-8", errors="replace") as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


def dataset_stats(dataset_path: str) -> dict:
    entries = read_dataset_entries(dataset_path, limit=100000)
    n_identity = sum(1 for e in entries if e.get("tag") == "identity")
    n_chat = len(entries) - n_identity
    return {
        "total": len(entries),
        "identity": n_identity,
        "conversations": n_chat,
        "path": dataset_path,
    }


def preview_text(text: str, max_len: int = 140) -> str:
    text = (text or "").replace("\n", " ").strip()
    if len(text) > max_len:
        return text[: max_len - 1] + "…"
    return text


def entry_summary(entry: dict, index: int, lang: str = "fr") -> str:
    """Une ligne lisible pour la liste visuelle du dataset."""
    msgs = entry.get("messages", []) if isinstance(entry, dict) else []
    if entry.get("tag") == "identity":
        tag = "🧬 identity" if lang == "en" else "🧬 identité"
    else:
        tag = "💬 chat"
    first_user = next(
        (m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "user"
         and isinstance(m.get("content"), str)),
        "(no text)" if lang == "en" else "(sans texte)",
    )
    saved = (entry.get("saved_at") or "")[:16].replace("T", " ")
    return f"#{index} {tag} {saved} — {preview_text(first_user)}"


# ---------------------------------------------------------------------------
# Divers
# ---------------------------------------------------------------------------
def folder_size_mb(path: str) -> float:
    total = 0
    if not os.path.isdir(path):
        return 0.0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return round(total / 1e6, 1)


def now_iso() -> str:
    return datetime.now().isoformat()
