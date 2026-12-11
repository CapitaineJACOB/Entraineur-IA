"""
Petit lanceur packagé en .exe : ouvre l'interface Entraîneur IA
avec le Python du système.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys


def app_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_python() -> str | None:
    root = app_dir()
    local_appdata = os.environ.get("LOCALAPPDATA", "")
    program_files = os.environ.get("ProgramFiles", "")
    # Préfère le Python système, puis les emplacements standards de Python 3.11
    # (utile juste après l'installation automatique), puis le venv local.
    candidates = [
        shutil.which("pythonw"),
        os.path.join(local_appdata, "Programs", "Python", "Python311", "pythonw.exe")
        if local_appdata else None,
        os.path.join(program_files, "Python311", "pythonw.exe")
        if program_files else None,
        r"C:\Python311\pythonw.exe",
        shutil.which("python"),
        os.path.join(local_appdata, "Programs", "Python", "Python311", "python.exe")
        if local_appdata else None,
        os.path.join(program_files, "Python311", "python.exe")
        if program_files else None,
        r"C:\Python311\python.exe",
        os.path.join(root, "gguf-env", "Scripts", "pythonw.exe"),
        os.path.join(root, "gguf-env", "Scripts", "python.exe"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def main() -> int:
    root = app_dir()
    os.chdir(root)
    script = os.path.join(root, "app", "desktop_app.py")
    if not os.path.isfile(script):
        print(f"desktop_app.py introuvable dans : {script}")
        input("Entrée pour fermer…")
        return 1

    python = find_python()
    if not python:
        print("Aucun Python 3.11 trouvé. Lance Installer_Dependances.bat :")
        print("il installera Python automatiquement, puis relance l'application.")
        input("Entrée pour fermer…")
        return 1

    # Lance l'UI sans bloquer le processus parent de façon visible
    creationflags = 0
    if sys.platform == "win32" and python.lower().endswith("pythonw.exe"):
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    try:
        subprocess.Popen([python, script], cwd=root, creationflags=creationflags)
    except Exception as e:
        # En mode windowed, on ne peut pas afficher la console, on log dans un fichier
        try:
            with open(os.path.join(root, "launcher_error.log"), "w", encoding="utf-8") as f:
                f.write(f"Échec du lancement : {e}\n")
        except Exception:
            pass
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
