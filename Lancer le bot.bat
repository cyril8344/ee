@echo off
rem ==========================================================================
rem  Double-clic = lance le bot XAU/USD en mode PAPER sur ce PC.
rem  Fermer la fenetre = arrete le bot.   Guide : deploy\windows\GUIDE.md
rem  (Pas d'accents dans ce fichier : cmd.exe les affiche mal.)
rem ==========================================================================
setlocal
cd /d "%~dp0"
title Bot XAU/USD - mode PAPER - fermer cette fenetre arrete le bot

rem "py -3.12 --version" ne suffit pas : avec le nouveau gestionnaire Python
rem (py install), il repond sans erreur meme si 3.12 manque. On lance vraiment 3.12.
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 goto :python_ok
where py >nul 2>&1
if errorlevel 1 goto :pas_de_python
echo Installation de Python 3.12 avec le gestionnaire Python de Windows...
py install 3.12
py -3.12 -c "import sys" >nul 2>&1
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
