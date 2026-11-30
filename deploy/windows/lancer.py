# ============================================================================
# Lancement du bot sur un PC Windows, à la demande (pas d'hébergement 24h/24).
# Appelé par « Lancer le bot.bat » (racine du dépôt) avec le Python de .venv.
#
# Étapes, chacune sautée si déjà faite :
#   1. bibliothèques Python (refaites seulement si backend/requirements.txt change)
#   2. fichier .env (créé une fois : mot de passe du tableau de bord, clé Twelve Data)
#      + alertes Telegram, proposées à chaque lancement tant qu'elles sont vides
#   3. interface React (reconstruite seulement si frontend/ a changé)
#   4. mode paper forcé dans la base locale
#   5. uvicorn sur 127.0.0.1:8000 (jamais joignable depuis le réseau), puis
#      ouverture du navigateur dès que le serveur répond.
# Fermer la fenêtre (ou Ctrl+C) arrête le bot.
# ============================================================================
import hashlib
import json
import os
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BACKEND = os.path.join(ROOT, "backend")
FRONTEND = os.path.join(ROOT, "frontend")
DIST = os.path.join(FRONTEND, "dist")
ENV_FILE = os.path.join(ROOT, ".env")
ENV_EXAMPLE = os.path.join(ROOT, ".env.example")
# Base hors du dossier du bot : sur le PC de Cyril ce dossier est sur le
# Bureau, synchronisé par OneDrive, qui verrouille le fichier SQLite pendant
# l'envoi (« sqlite3.OperationalError: disk I/O error » sur PRAGMA
# journal_mode=WAL, constaté le 30/11/2026). %LOCALAPPDATA% n'est jamais
# synchronisé. Hors Windows : dans backend/, comme avant.
_LOCAL = os.environ.get("LOCALAPPDATA")
DATA_DIR = os.path.join(_LOCAL, "bot-trading") if _LOCAL else BACKEND
DB_PATH = os.path.join(DATA_DIR, "xau_bot.db")
OLD_DB_PATH = os.path.join(BACKEND, "xau_bot.db")
HOST, PORT = "127.0.0.1", 8000
URL = f"http://localhost:{PORT}"


def titre(txt: str) -> None:
    print()
    print("=" * 70)
    print(" " + txt)
    print("=" * 70)


def arret(msg: str) -> None:
    print()
    print("PROBLEME : " + msg)
    print()
    input("Appuie sur Entree pour fermer cette fenetre.")
    sys.exit(1)


# --------------------------------------------------------------------------- #
# 1. Bibliothèques Python
# --------------------------------------------------------------------------- #
def installer_python() -> None:
    req = os.path.join(BACKEND, "requirements.txt")
    stamp = os.path.join(ROOT, ".venv", "requirements.installed")
    with open(req, "rb") as fh:
        voulu = fh.read()
    if os.path.exists(stamp):
        with open(stamp, "rb") as fh:
            if fh.read() == voulu:
                return
    titre("Installation des bibliotheques Python (5 a 10 min la premiere fois)")
    subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip", "-q"])
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-r", req])
    if r.returncode != 0:
        arret("l'installation des bibliotheques Python a echoue (voir les lignes au-dessus).")
    with open(stamp, "wb") as fh:
        fh.write(voulu)


# --------------------------------------------------------------------------- #
# 2. Fichier .env
# --------------------------------------------------------------------------- #
def _poser(lignes: list, cle: str, valeur: str) -> list:
    """Remplace la PREMIÈRE ligne « CLE= » ou « # CLE= » ; sinon ajoute.

    Remplacer plutôt qu'ajouter en fin : les chargeurs de .env du backend
    (auth.py, data_provider.py) gardent la première occurrence
    (os.environ.setdefault), donc une ligne vide laissée plus haut
    l'emporterait sur la valeur ajoutée en bas.
    """
    for i, l in enumerate(lignes):
        nue = l.lstrip("#").strip()
        if nue.split("=", 1)[0].strip() == cle and "=" in nue:
            lignes[i] = f"{cle}={valeur}\n"
            return lignes
    lignes.append(f"{cle}={valeur}\n")
    return lignes


def preparer_env() -> None:
    if os.path.exists(ENV_FILE):
        return
    titre("Premier lancement : reglages (une seule fois)")
    print("Le tableau de bord demande un identifiant et un mot de passe.")
    print("L'identifiant sera : admin")
    while True:
        mdp = input("Choisis un mot de passe : ").strip()
        if not mdp:
            print("  Le mot de passe ne peut pas etre vide.")
        elif mdp.lower() == "changeme":
            print("  Choisis autre chose que 'changeme'.")
        elif any(c in mdp for c in "\"'#"):
            print("  Evite les caracteres \" ' et #.")
        else:
            break
    print()
    print("Cle Twelve Data (donnees de marche en temps reel).")
    print("Colle-la puis Entree. Sans cle, appuie juste sur Entree :")
    print("le bot utilisera Yahoo Finance (donnees retardees).")
    td = input("Cle Twelve Data : ").strip()

    with open(ENV_EXAMPLE, "r", encoding="utf-8") as fh:
        lignes = fh.readlines()
    lignes = _poser(lignes, "ADMIN_USERNAME", "admin")
    lignes = _poser(lignes, "ADMIN_PASSWORD", mdp)
    lignes = _poser(lignes, "AUTH_SECRET", secrets.token_hex(32))
    if td:
        lignes = _poser(lignes, "TWELVEDATA_API_KEY", td)
    with open(ENV_FILE, "w", encoding="utf-8") as fh:
        fh.writelines(lignes)
    print()
    print(f"Reglages enregistres dans {ENV_FILE}")
    print("(fichier prive : il n'est jamais envoye sur GitHub)")


def _lire_env() -> dict:
    vals = {}
    with open(ENV_FILE, "r", encoding="utf-8") as fh:
        for l in fh:
            l = l.strip()
            if l and not l.startswith("#") and "=" in l:
                k, v = l.split("=", 1)
                vals.setdefault(k.strip(), v.strip())  # première occurrence, comme le backend
    return vals


def _telegram(token: str, methode: str, donnees: dict = None):
    """Appel direct à l'API Telegram. Renvoie (ok, description)."""
    url = f"https://api.telegram.org/bot{token}/{methode}"
    req = urllib.request.Request(url, data=json.dumps(donnees or {}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return True, json.loads(r.read().decode()).get("result")
    except urllib.error.HTTPError as e:
        try:
            return False, json.loads(e.read().decode()).get("description", str(e))
        except Exception:
            return False, str(e)
    except Exception as e:
        return False, f"Telegram injoignable, verifie la connexion internet : {e}"


def preparer_telegram() -> None:
    """Propose de remplir les alertes Telegram tant qu'elles sont vides.

    Les valeurs sont tapées ici, sur le PC, et écrites dans .env : elles ne
    passent par aucune conversation ni par GitHub. Chaque valeur est vérifiée
    auprès de Telegram avant d'être enregistrée, pour qu'une faute de frappe
    ne laisse pas des alertes muettes sans que personne le sache.
    """
    vals = _lire_env()
    if vals.get("TELEGRAM_BOT_TOKEN") and vals.get("TELEGRAM_CHAT_ID"):
        print("Alertes Telegram : configurees.")
        return
    if vals.get("TELEGRAM_DESACTIVE") == "1":
        # Refus explicite de Cyril (30/11/2026) : ne plus reposer la question.
        print("Alertes Telegram : desactivees (supprime TELEGRAM_DESACTIVE=1 dans .env pour les remettre).")
        return
    titre("Alertes Telegram (un message a chaque ouverture / fermeture de trade)")
    print("Tu n'en veux pas ? Appuie juste sur Entree : la question ne sera plus posee.")
    print()
    print("1) Jeton du bot : dans Telegram, ecris a @BotFather -> /mybots -> ton bot -> API Token")
    token = input("Jeton du bot : ").strip()
    if not token:
        with open(ENV_FILE, "r", encoding="utf-8") as fh:
            lignes = fh.readlines()
        with open(ENV_FILE, "w", encoding="utf-8") as fh:
            fh.writelines(_poser(lignes, "TELEGRAM_DESACTIVE", "1"))
        print("  Telegram desactive : la question ne sera plus posee.")
        print("  Pour le remettre : supprime la ligne TELEGRAM_DESACTIVE=1 dans .env, puis relance.")
        return
    ok, info = _telegram(token, "getMe")
    if not ok:
        print(f"  Jeton non accepte ({info}). Rien n'est enregistre.")
        return
    nom = (info or {}).get("username", "ton bot")
    print(f"  Jeton valide : bot @{nom}")
    print()
    print(f"2) Ton identifiant (chat ID) : ecris d'abord /start a @{nom},")
    print("   puis demande ton identifiant a @userinfobot (le nombre apres 'Id').")
    chat = input("Chat ID : ").strip()
    if not chat:
        print("  Telegram passe pour cette fois.")
        return
    ok, info = _telegram(token, "sendMessage",
                         {"chat_id": chat, "text": "✅ Bot XAU/USD : alertes Telegram activees sur ton PC."})
    if not ok:
        print(f"  Envoi impossible ({info}).")
        print(f"  Verifie le chat ID et que tu as bien ecrit /start a @{nom}. Rien n'est enregistre.")
        return
    with open(ENV_FILE, "r", encoding="utf-8") as fh:
        lignes = fh.readlines()
    lignes = _poser(lignes, "TELEGRAM_BOT_TOKEN", token)
    lignes = _poser(lignes, "TELEGRAM_CHAT_ID", chat)
    with open(ENV_FILE, "w", encoding="utf-8") as fh:
        fh.writelines(lignes)
    print("  Message de test envoye : regarde ton telephone. Alertes Telegram enregistrees.")


# --------------------------------------------------------------------------- #
# 3. Interface (React → frontend/dist, servi par uvicorn comme sur Railway)
# --------------------------------------------------------------------------- #
def _empreinte_frontend() -> str:
    h = hashlib.sha256()
    fichiers = ["package.json", "package-lock.json", "index.html", "vite.config.js"]
    for dossier in ("src", "public"):
        base = os.path.join(FRONTEND, dossier)
        for racine, _, noms in os.walk(base):
            for n in noms:
                fichiers.append(os.path.relpath(os.path.join(racine, n), FRONTEND))
    for rel in sorted(fichiers):
        p = os.path.join(FRONTEND, rel)
        if os.path.isfile(p):
            h.update(rel.replace("\\", "/").encode())
            with open(p, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


def _trouver_npm() -> str:
    for nom in ("npm.cmd", "npm"):
        p = shutil.which(nom)
        if p:
            return p
    for base in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                 os.environ.get("LOCALAPPDATA", "")):
        p = os.path.join(base, "nodejs", "npm.cmd") if base else ""
        if p and os.path.exists(p):
            return p
    return ""


def construire_interface() -> None:
    stamp = os.path.join(DIST, ".empreinte")
    voulu = _empreinte_frontend()
    if os.path.exists(os.path.join(DIST, "index.html")) and os.path.exists(stamp):
        with open(stamp, "r", encoding="utf-8") as fh:
            if fh.read().strip() == voulu:
                return
    npm = _trouver_npm()
    if not npm:
        arret("Node.js n'est pas installe (necessaire pour construire l'interface).\n"
              "Installe-le (voir le guide, etape 1), puis relance « Lancer le bot ».")
    titre("Construction de l'interface (1 a 3 min)")
    r = subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=FRONTEND)
    if r.returncode != 0:
        arret("npm ci a echoue (voir les lignes au-dessus).")
    r = subprocess.run([npm, "run", "build"], cwd=FRONTEND)
    if r.returncode != 0:
        arret("la construction de l'interface a echoue (voir les lignes au-dessus).")
    with open(stamp, "w", encoding="utf-8") as fh:
        fh.write(voulu)


# --------------------------------------------------------------------------- #
# 4. Mode paper
# --------------------------------------------------------------------------- #
def deplacer_base() -> None:
    """Recopie une fois l'ancienne base backend/xau_bot.db vers DATA_DIR."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if DB_PATH == OLD_DB_PATH or os.path.exists(DB_PATH) or not os.path.exists(OLD_DB_PATH):
        return
    for suffixe in ("", "-wal", "-shm"):
        if os.path.exists(OLD_DB_PATH + suffixe):
            shutil.copy2(OLD_DB_PATH + suffixe, DB_PATH + suffixe)
    print(f"Base de donnees deplacee hors de OneDrive : {DB_PATH}")


def forcer_paper() -> None:
    """Remet la base locale en paper si elle a été passée en live.

    Sans MetaTrader5 installé, broker.make_broker retombe de toute façon sur
    PaperBroker ; ceci garde en plus l'affichage et les filtres de trades
    (mode=...) cohérents avec ce qui tourne réellement.
    """
    if not os.path.exists(DB_PATH):
        return  # base neuve : database.DEFAULT_SETTINGS["mode"] == "paper"
    try:
        con = sqlite3.connect(DB_PATH)
        row = con.execute("SELECT data FROM settings WHERE id = 1").fetchone()
        if row:
            data = json.loads(row[0])
            if data.get("mode", "paper") != "paper":
                data["mode"] = "paper"
                con.execute("UPDATE settings SET data = ? WHERE id = 1", (json.dumps(data),))
                con.commit()
                print("Base locale : mode remis sur PAPER.")
        con.close()
    except sqlite3.Error as e:
        print(f"(Verification du mode paper impossible : {e})")


# --------------------------------------------------------------------------- #
# 5. Démarrage
# --------------------------------------------------------------------------- #
def _repond() -> bool:
    try:
        with urllib.request.urlopen(URL + "/", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def _port_pris() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex((HOST, PORT)) == 0


def _ouvrir_quand_pret() -> None:
    for _ in range(180):  # 6 min max
        if _repond():
            webbrowser.open(URL)
            print()
            print(f">>> Tableau de bord ouvert : {URL}  (identifiant : admin)")
            print(">>> Pour ARRETER le bot : ferme cette fenetre.")
            print()
            return
        time.sleep(2)
    print(f"Le serveur ne repond pas encore. Essaie d'ouvrir {URL} a la main.")


def demarrer() -> None:
    if _port_pris():
        if _repond():
            print("Le bot tourne deja : ouverture du tableau de bord.")
            webbrowser.open(URL)
            time.sleep(3)
            sys.exit(0)
        arret(f"le port {PORT} est deja utilise par un autre programme.")
    titre("Demarrage du bot (mode PAPER, aucun ordre reel)")
    print("Les messages du bot defilent ci-dessous. Ne ferme pas cette fenetre")
    print("tant que tu veux que le bot tourne.")
    env = dict(os.environ, XAU_DB_PATH=DB_PATH, PYTHONUTF8="1")
    threading.Thread(target=_ouvrir_quand_pret, daemon=True).start()
    try:
        subprocess.run([sys.executable, "-m", "uvicorn", "--app-dir", "backend", "main:app",
                        "--host", HOST, "--port", str(PORT)], cwd=ROOT, env=env)
    except KeyboardInterrupt:
        pass
    print()
    print("Bot arrete.")


def main() -> None:
    os.chdir(ROOT)
    if sys.version_info[:2] != (3, 12):
        arret(f"il faut Python 3.12 (trouve : {sys.version.split()[0]}).")
    installer_python()
    preparer_env()
    preparer_telegram()
    construire_interface()
    deplacer_base()
    forcer_paper()
    demarrer()


if __name__ == "__main__":
    main()
