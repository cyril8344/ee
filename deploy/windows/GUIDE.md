# Lancer le bot sur ton PC Windows

Le bot tourne **seulement quand tu le lances**, sur ton PC, en **mode paper**
(aucun ordre réel). Quand tu fermes la fenêtre, il s'arrête. Rien n'est payé,
rien ne tourne ailleurs.

---

## Étape 1 — Installer Python et Node.js (une seule fois)

Le plus simple : passe à l'étape 2 et double-clique sur **Lancer le bot**.
S'il ne trouve pas Python, il te propose de tout installer : tape **O**,
attends la fin, ferme la fenêtre et relance.

Si tu préfères le faire à la main :

1. **Python 3.12** (pas 3.13 : certaines bibliothèques du bot ne s'y installent pas)
   → https://www.python.org/downloads/windows/ → « Python 3.12.x » → *Windows installer (64-bit)*.
   Pendant l'installation, coche **« Add python.exe to PATH »**.
2. **Node.js** (version LTS) → https://nodejs.org → bouton *LTS* → installer avec les options par défaut.

## Étape 2 — Récupérer le bot (une seule fois)

1. Télécharge le dossier : https://github.com/cyril8344/ee/archive/refs/heads/main.zip
2. Clic droit sur le fichier `ee-main.zip` → **Extraire tout…** → choisis par exemple
   `Documents\bot-trading`.
3. Ouvre le dossier extrait (`ee-main`) : tu y vois **Lancer le bot** et **Arreter le bot**.
   Astuce : clic droit sur *Lancer le bot* → *Envoyer vers* → *Bureau (créer un raccourci)*.

## Étape 3 — Lancer

Double-clic sur **Lancer le bot**.

- **La première fois** (10 à 15 min) : il installe ce qu'il faut, puis te demande
  1. un **mot de passe** pour le tableau de bord (l'identifiant est `admin`) ;
  2. ta **clé Twelve Data** (colle-la, ou appuie sur Entrée pour passer :
     le bot utilisera alors Yahoo Finance, données retardées).
- **Les fois suivantes** : moins d'une minute.

Le tableau de bord s'ouvre tout seul dans ton navigateur : **http://localhost:8000**.
Connecte-toi avec `admin` et ton mot de passe.

Si Windows affiche « Windows a protégé votre ordinateur », clique sur
*Informations complémentaires* → *Exécuter quand même* (le fichier vient de ton dépôt).

## Étape 4 — Arrêter

**Ferme la fenêtre noire** du bot. C'est tout.

Si tu ne la retrouves plus : double-clic sur **Arreter le bot**.

> Le bot ne trade que pendant les sessions de Londres (8h–12h) et de New York
> (14h–18h, heure de Paris). En dehors, il tourne mais n'ouvre rien. Si ton PC
> se met en veille, le bot est en pause pendant ce temps.

---

## Tes secrets (clés, mot de passe)

Ils sont dans le fichier **`.env`** du dossier du bot. Il est créé au premier
lancement et **n'est jamais envoyé sur GitHub** (il est exclu du dépôt).

Pour ajouter ou changer une clé (Telegram, Finnhub, FRED…) :
ouvre `.env` avec le **Bloc-notes**, remplis la ligne voulue après le `=`
(exemple : `TELEGRAM_BOT_TOKEN=123456:ABC...`), enregistre, puis relance le bot.

- Ne laisse jamais `ADMIN_PASSWORD=` vide.
- Ne partage jamais ce fichier, ne le colle jamais dans une conversation publique.
- Pour recommencer les réglages de zéro : supprime `.env` et relance.

## Alertes Telegram

Au démarrage, tant que Telegram n'est pas réglé, le lanceur te le propose.
Tu n'en veux pas ? Appuie sur Entrée : la question ne sera plus jamais posée
(pour la retrouver, supprime la ligne `TELEGRAM_DESACTIVE=1` dans `.env`).

1. **Jeton du bot** : dans Telegram, écris à **@BotFather** → `/mybots` → ton bot → *API Token*.
2. **Chat ID** : écris d'abord `/start` à ton bot, puis demande ton identifiant à **@userinfobot**.

Le lanceur vérifie les deux auprès de Telegram et t'envoie un message de test
avant de les enregistrer dans `.env`. Sur le tableau de bord, en haut,
« ✈ Telegram actif » et le bouton **Tester** te confirment que ça marche.

## Tes données

L'historique des trades est dans `%LOCALAPPDATA%\bot-trading\xau_bot.db`
(tape ce chemin dans la barre d'adresse de l'Explorateur pour le trouver). Il est
volontairement **hors du Bureau** : OneDrive synchronise le Bureau et abîmait la
base (« disk I/O error »). Il reste sur ton PC d'un lancement à l'autre, et il est
partagé par tous les dossiers du bot. (L'historique de Railway, lui, a disparu avec le projet.)

## Mettre à jour le bot

Quand une nouvelle version est prête :

1. Télécharge et extrais le nouveau `main.zip` (étape 2) dans un **nouveau** dossier.
2. Copie de l'ancien dossier vers le nouveau le fichier **`.env`**
   (l'historique des trades, lui, n'a pas besoin d'être copié : il est rangé à part).
3. Lance le bot depuis le nouveau dossier (la réinstallation se fait toute seule).

## Mode paper : garanti comment ?

- À chaque lancement, si la base locale a été passée en « live », elle est
  remise en **paper**.
- Le mode live nécessite MetaTrader 5 et sa bibliothèque Python, que ce
  lancement n'installe pas : sans elle, le bot retombe de toute façon en paper.
- Le tableau de bord n'est accessible que depuis ton PC (adresse `127.0.0.1`),
  pas depuis le réseau ni Internet.

## En cas de problème

La fenêtre noire affiche **PROBLEME : …** avec la raison. Fais une capture
d'écran de la fenêtre et envoie-la dans le projet.
