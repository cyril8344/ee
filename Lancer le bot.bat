@echo off
rem ==========================================================================
rem  Double-clic = lance le bot XAU/USD en mode PAPER sur ce PC.
rem  Fermer la fenetre = arrete le bot.   Guide : deploy\windows\GUIDE.md
rem  (Pas d'accents dans ce fichier : cmd.exe les affiche mal.)
rem ==========================================================================
setlocal
cd /d "%~dp0"
title Bot XAU/USD - mode PAPER - fermer cette fenetre arrete le bot

rem Avec le nouveau gestionnaire Python de Windows (py install), "py -3.12"
rem rend la main SANS code d'erreur meme quand 3.12 manque : on verifie donc
rem ce que Python 3.12 affiche reellement.
call :verifier_312
if not errorlevel 1 goto :python_ok
where py >nul 2>&1
if errorlevel 1 goto :pas_de_python
echo Installation de Python 3.12 avec le gestionnaire Python de Windows...
set PYTHON_MANAGER_CONFIRM=false
py install -y 3.12
call :verifier_312
if errorlevel 1 goto :pas_de_python
:python_ok

if exist ".venv\Scripts\python.exe" goto :lancer
echo Premiere installation : creation de l'environnement Python...
py -3.12 -m venv .venv
if not exist ".venv\Scripts\python.exe" goto :echec

:lancer
".venv\Scripts\python.exe" "deploy\windows\lancer.py"
echo.
pause
exit /b 0

:pas_de_python
echo.
echo Python 3.12 n'est pas installe sur ce PC.
echo.
choice /c ON /m "L'installer maintenant avec winget, ainsi que Node.js"
if errorlevel 2 goto :manuel
winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
winget install -e --id OpenJS.NodeJS.LTS --accept-package-agreements --accept-source-agreements
echo.
echo Installation terminee. Ferme cette fenetre puis relance "Lancer le bot".
pause
exit /b 0

:manuel
echo.
echo Installe Python 3.12 depuis https://www.python.org/downloads/windows/
echo puis relance "Lancer le bot". Voir deploy\windows\GUIDE.md, etape 1.
pause
exit /b 1

:echec
echo.
echo PROBLEME : la creation de l'environnement Python a echoue.
pause
exit /b 1

:verifier_312
py -3.12 -c "import sys; print('PY312' + ('OK' if sys.version_info[:2] == (3, 12) else 'NON'))" 2>nul | find "PY312OK" >nul
exit /b %errorlevel%
