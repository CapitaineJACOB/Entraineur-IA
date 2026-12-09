@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"
title Entraineur IA - Installation des dependances
color 0B

set "CHECK_ONLY="
if /I "%~1"=="check" set "CHECK_ONLY=1"
if /I "%~1"=="--check" set "CHECK_ONLY=1"

set "SHORTCUT_ONLY="
if /I "%~1"=="raccourci" set "SHORTCUT_ONLY=1"
if /I "%~1"=="shortcut" set "SHORTCUT_ONLY=1"

if defined SHORTCUT_ONLY goto :shortcut_only

echo ============================================================
echo   Entraineur IA - Installation des dependances
echo ============================================================
echo.
echo Ce script installe Python 3.11 automatiquement s'il est absent,
echo puis les bibliotheques requises.
echo Il ajoute aussi l'application a la recherche Windows.
echo Il faut une connexion Internet. Telechargement : plusieurs Go.
echo.

if not exist "app\desktop_app.py" (
  echo [ATTENTION] Le dossier "app" est introuvable a cote de ce script.
  echo Place ce .bat dans le meme dossier que EntraineurIA.exe.
  echo.
)

if not exist "requirements.txt" goto :no_requirements

REM ---------- Detection de Python ----------
:find_python
set "PYEXE="
set "CAND="

REM 1) Emplacements standards (utilisateur ou tous utilisateurs).
for %%P in (
  "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
  "%ProgramFiles%\Python311\python.exe"
  "C:\Python311\python.exe"
) do (
  if exist "%%~P" (
    "%%~P" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32 else 1)" >nul 2>nul
    if not errorlevel 1 if not defined PYEXE set "PYEXE=%%~P"
  )
)
if defined PYEXE goto :python_found

REM 2) Lanceur Python pour Windows : version 3.11 64 bits.
py -3.11-64 -c "import sys" >nul 2>nul
if not errorlevel 1 (
  for /f "delims=" %%P in ('py -3.11-64 -c "import sys; print(sys.executable)"') do set "CAND=%%P"
  if defined CAND (
    "!CAND!" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32 else 1)" >nul 2>nul
    if not errorlevel 1 set "PYEXE=!CAND!"
  )
)
if defined PYEXE goto :python_found

REM 3) Lanceur Python 3.11 (si la variante -64 n'est pas disponible).
set "CAND="
py -3.11 -c "import sys" >nul 2>nul
if not errorlevel 1 (
  for /f "delims=" %%P in ('py -3.11 -c "import sys; print(sys.executable)"') do set "CAND=%%P"
  if defined CAND (
    "!CAND!" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32 else 1)" >nul 2>nul
    if not errorlevel 1 set "PYEXE=!CAND!"
  )
)
if defined PYEXE goto :python_found

REM 4) Python present dans le PATH.
set "CAND="
python -c "import sys" >nul 2>nul
if not errorlevel 1 (
  for /f "delims=" %%P in ('python -c "import sys; print(sys.executable)"') do set "CAND=%%P"
  if defined CAND (
    "!CAND!" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32 else 1)" >nul 2>nul
    if not errorlevel 1 set "PYEXE=!CAND!"
  )
)
if defined PYEXE goto :python_found

if defined CHECK_ONLY (
  echo.
  echo [INFO] Python 3.11 64 bits est absent.
  echo En mode verification, aucune installation automatique n'est lancee.
  echo Relance ce script sans argument pour installer Python automatiquement.
  echo.
  exit /b 1
)
goto :install_python

:python_found
set "PY=%PYEXE%"
echo Python detecte :
"%PY%" --version
echo Chemin         : %PY%
echo.

for %%P in ("%PY%") do set "PYDIR=%%~dpP"
if not exist "%PYDIR%pythonw.exe" goto :no_pythonw

if defined CHECK_ONLY (
  echo Mode verification : Python est pret, aucune installation effectuee.
  echo Pour installer les dependances, relance ce script sans argument.
  exit /b 0
)

REM ---------- Mise a jour de pip ----------
echo Mise a jour de pip...
"%PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :pip_error
echo.

REM ---------- Choix PyTorch ----------
echo Quelle version de PyTorch installer ?
echo   [1] NVIDIA / CUDA 11.8  - recommande pour l'entrainement GPU
echo   [2] CPU uniquement       - plus leger, mais tres lent
echo.
set "GPU_CHOICE=1"
set /p "GPU_CHOICE=Ton choix [1] : "
if "%GPU_CHOICE%"=="2" goto :torch_cpu
set "GPU_CHOICE=1"

:torch_cuda
echo.
echo Installation de PyTorch CUDA 11.8...
echo Cela peut prendre 10 a 30 minutes.
"%PY%" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
if errorlevel 1 goto :torch_error
goto :torch_installed

:torch_cpu
echo.
echo Installation de PyTorch CPU...
"%PY%" -m pip install torch==2.7.1 torchvision==0.22.1
if errorlevel 1 goto :torch_error

:torch_installed
echo.
echo Installation des autres bibliotheques...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :pip_error
echo.

REM ---------- llama-cpp-python (optionnel) ----------
echo Installation de llama-cpp-python pour les modeles GGUF...
if "%GPU_CHOICE%"=="2" (
  set "LLAMA_INDEX=https://abetlen.github.io/llama-cpp-python/whl/cpu"
) else (
  set "LLAMA_INDEX=https://abetlen.github.io/llama-cpp-python/whl/cu121"
)
"%PY%" -m pip install llama-cpp-python --only-binary=:all: --extra-index-url "%LLAMA_INDEX%"
if errorlevel 1 (
  echo.
  echo [INFO] llama-cpp-python n'a pas pu etre installe automatiquement.
  echo L'application fonctionnera quand meme avec les modeles HuggingFace.
  echo Pour le GGUF, installe-le plus tard avec :
  echo   python -m pip install llama-cpp-python
  echo.
)

REM ---------- Verification des imports ----------
echo.
echo Verification des imports Python...
"%PY%" -c "import customtkinter, torch, torchvision, transformers, peft, trl, datasets, accelerate, bitsandbytes, safetensors, sentencepiece; print('Imports OK')"
if errorlevel 1 (
  echo [ATTENTION] Certains imports ont echoue. Regarde les erreurs ci-dessus.
  echo.
)

REM ---------- Outils export GGUF ----------
echo Verification des outils d'export GGUF...
where git >nul 2>nul
if errorlevel 1 (
  echo [INFO] Git absent. Il est requis pour cloner llama.cpp lors de l'export GGUF.
  echo        Installe-le : https://git-scm.com/download/win
)
where cmake >nul 2>nul
if errorlevel 1 (
  echo [INFO] CMake absent. Il est requis pour compiler llama-quantize.
  echo        Installe-le : https://cmake.org/download/
)
echo.
echo Pour compiler llama.cpp, il faut aussi les "Visual Studio Build Tools"
echo avec la charge de travail "Developpement Desktop en C++".
echo.

REM ---------- Raccourci dans la recherche Windows ----------
call :create_shortcut
echo.

echo ============================================================
echo   Installation terminee.
echo ============================================================
echo.
set "LAUNCH="
set /p "LAUNCH=Lancer EntraineurIA maintenant ? [O/n] : "
if /I "%LAUNCH%"=="n" goto :done
if exist "EntraineurIA.exe" (
  start "" "EntraineurIA.exe"
) else (
  echo EntraineurIA.exe introuvable.
)
goto :done

:install_python
echo.
echo ============================================================
echo   Installation automatique de Python 3.11
echo ============================================================
echo.
echo Python 3.11 64 bits est absent.
echo Cette etape peut prendre quelques minutes.
echo.

REM --- Essai avec winget ---
if defined PY_WINGET_TRIED goto :python_direct
set "PY_WINGET_TRIED=1"
where winget >nul 2>nul
if errorlevel 1 goto :python_direct
echo Installation avec winget...
winget install --id Python.Python.3.11 -e --scope user --silent --accept-package-agreements --accept-source-agreements
if errorlevel 1 (
  echo.
  echo [INFO] winget n'a pas pu installer Python.
  echo Telechargement direct depuis python.org...
  goto :python_direct
)
call :add_python_to_path
goto :find_python

:python_direct
if defined PY_DIRECT_TRIED goto :python_install_failed
set "PY_DIRECT_TRIED=1"
set "PY_URL=https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe"
set "PY_SHA256=5ee42c4eee1e6b4464bb23722f90b45303f79442df63083f05322f1785f5fdde"
set "PY_INSTALLER=%TEMP%\python-3.11.9-amd64.exe"
if exist "%PY_INSTALLER%" del /f /q "%PY_INSTALLER%" >nul 2>nul

echo.
echo Telechargement de Python 3.11.9 depuis python.org...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri '%PY_URL%' -OutFile '%PY_INSTALLER%' -UseBasicParsing -TimeoutSec 600 -ErrorAction Stop"
if errorlevel 1 goto :python_install_failed
if not exist "%PY_INSTALLER%" goto :python_install_failed

echo Verification du fichier telecharge...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$h=(Get-FileHash -LiteralPath '%PY_INSTALLER%' -Algorithm SHA256).Hash.ToLower(); if ($h -ne '%PY_SHA256%') { exit 1 }"
if errorlevel 1 (
  del /f /q "%PY_INSTALLER%" >nul 2>nul
  goto :python_install_failed
)
powershell -NoProfile -ExecutionPolicy Bypass -Command "Unblock-File -LiteralPath '%PY_INSTALLER%' -ErrorAction SilentlyContinue"

echo Installation silencieuse de Python 3.11.9...
start /wait "" "%PY_INSTALLER%" /quiet InstallAllUsers=0 InstallLauncherAllUsers=0 PrependPath=1 Include_launcher=1 Include_pip=1 Include_tcltk=1 Include_test=0 AssociateFiles=0
set "PY_RC=%ERRORLEVEL%"
del /f /q "%PY_INSTALLER%" >nul 2>nul
if not "%PY_RC%"=="0" if not "%PY_RC%"=="3010" goto :python_install_failed
call :add_python_to_path
echo Installation terminee. Verification de Python...
goto :find_python

:add_python_to_path
set "PATH=%LOCALAPPDATA%\Programs\Python\Python311;%LOCALAPPDATA%\Programs\Python\Python311\Scripts;%ProgramFiles%\Python311;%ProgramFiles%\Python311\Scripts;%PATH%"
goto :eof

:python_install_failed
echo.
echo [ERREUR] L'installation automatique de Python 3.11 a echoue.
echo.
echo Verifie ta connexion Internet, puis relance ce script.
echo Si le probleme persiste, installe Python 3.11.9 64 bits :
echo   https://www.python.org/downloads/release/python-3119/
echo Pendant l'installation, coche "Add python.exe to PATH".
echo.
pause
exit /b 1

:no_pythonw
echo.
echo [ERREUR] pythonw.exe est introuvable a cote de python.exe.
echo L'installation de Python 3.11 semble incomplete.
echo.
echo Relance ce script : il reinstalle Python automatiquement si besoin.
echo.
pause
exit /b 1

:no_requirements
echo.
echo [ERREUR] requirements.txt est introuvable a cote de ce script.
echo Telecharge a nouveau l'application depuis GitHub.
echo.
pause
exit /b 1

:torch_error
echo.
echo [ERREUR] L'installation de PyTorch a echoue.
echo Verifie ta connexion Internet et relance le script.
echo.
pause
exit /b 1

:pip_error
echo.
echo [ERREUR] Une installation Python a echoue.
echo Essaie de relancer le script. Si le probleme persiste :
echo   python -m pip install -r requirements.txt
echo.
pause
exit /b 1

:done
echo.
echo Tu peux fermer cette fenetre.
pause
exit /b 0

:shortcut_only
echo ============================================================
echo   Entraineur IA - Raccourci Windows
echo ============================================================
echo.
call :create_shortcut
set "SC_RC=%ERRORLEVEL%"
echo.
pause
exit /b %SC_RC%

:create_shortcut
echo.
echo Ajout de l'application a la recherche Windows...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0app\creer_raccourci.ps1"
if errorlevel 1 (
  echo [INFO] Raccourci non cree.
  echo        Verifie que EntraineurIA.exe est present, puis relance ce script.
  exit /b 1
)
echo [OK] Recherche Windows : tape "Entraineur IA" pour lancer l'application.
exit /b 0
