@echo off
cd /d "%~dp0"
title Build EntraineurIA.exe
echo Construction de EntraineurIA.exe (lanceur léger)...
python -m PyInstaller --noconfirm --clean --onefile --windowed --name "EntraineurIA" --icon "icon.ico" launcher.py
if errorlevel 1 (
  echo Echec du build.
  pause
  exit /b 1
)
copy /Y "dist\EntraineurIA.exe" "..\EntraineurIA.exe" >nul
rmdir /S /Q "build" >nul 2>&1
rmdir /S /Q "dist" >nul 2>&1
del /Q "EntraineurIA.spec" >nul 2>&1
del /Q "EntraineurIA.spec" >nul 2>&1
echo.
echo OK : EntraineurIA.exe est pret a la racine du projet
echo (fichiers temporaires de compilation nettoyes)
echo Double-clique dessus pour ouvrir l'interface.
pause
