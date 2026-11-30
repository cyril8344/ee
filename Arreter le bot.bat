@echo off
rem ==========================================================================
rem  Arrete le bot lance par "Lancer le bot.bat" (serveur sur le port 8000).
rem  Utile si la fenetre du bot a ete perdue ; sinon, la fermer suffit.
rem ==========================================================================
powershell -NoProfile -Command "$c = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue; if ($c) { $c | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }; Write-Host 'Bot arrete.' } else { Write-Host 'Le bot ne tournait pas.' }"
pause
