"""Labo de recherche de la stratégie C — banc d'essai + carnet.

Ce module est l'outil du « chercheur » (skill Claude lancé à la demande, voir
`.claude/skills/chercheur-strategie-c/SKILL.md`). Il ne tourne JAMAIS dans la
boucle de trading, n'est importé ni par `main.py` ni par la stratégie, et
n'écrit jamais dans un module de stratégie en dehors d'un test (les réglages
sont restaurés par `pretrain.run_pretrain`). Un résultat ne change rien au bot :
seule une PR fusionnée par un humain le fait.

────────────────────────────────────────────────────────────────────────────
POURQUOI CE N'EST NI L'ANCIEN `researcher_agent` NI LA LLM GATE
────────────────────────────────────────────────────────────────────────────
`researcher_agent.py` faisait une grille RSI/ADX sur un mois in-sample et
l'appliquait au live toutes les 4 h. La LLM Gate demandait à un LLM, en direct,
s'il fallait prendre chaque trade. Le défaut commun : une décision en direct,
jamais testée. Ici, tout est hors ligne, et chaque idée doit passer cinq
barrières avant d'être seulement proposée :

1. **Pré-enregistrement** (`enregistrer`) : l'idée, sa source, son raisonnement
   et le résultat attendu sont écrits dans le carnet AVANT le test, avec une
   empreinte. On ne peut plus réécrire l'hypothèse après avoir vu le chiffre.
2. **Au plus 3 réglages**, tous pris dans `CATALOGUE` (bornes comprises).
   Une idée déjà testée (mêmes réglages, mêmes valeurs) est refusée.
3. **Budget** : `budget_mensuel` tests par mois calendaire, pas plus.
4. **Barre qui monte** (correction de Bonferroni) : l'espérance par trade du
   candidat doit être positive avec un seuil z = Φ⁻¹(1 − α/N), N = nombre
   d'idées DÉJÀ testées sur cette période (celle-ci comprise). À α = 5 % :
   z = 1.64 pour la 1re idée, 2.58 pour la 10e, 2.81 pour la 20e. Essayer
   beaucoup coûte donc de plus en plus cher, ce qui est exactement le prix
   réel des tests multiples (20 essais au hasard → 64 % de chances d'en
   voir un « significatif » à 5 % sans correction).
5. **Test du hasard** : quand l'idée retire des trades (filtre), on tire 2 000
   sous-ensembles AU HASARD de même taille parmi les trades de la référence.
   Si le hasard fait aussi bien dans plus de 5 % des tirages, le filtre n'a
   rien sélectionné.

Plus les règles du projet (CLAUDE.md) : PF > 1 dans ≥ 75 % des fenêtres ET
std_pf < 0.30, au moins `MIN_TRADES` trades, alerte si WR > 58 %.

Une idée qui passe tout devient « candidate ». Elle a alors droit, une seule
fois, au **coffre** : les derniers mois de données, que AUCUN test n'a vus.
Un coffre ouvert est usé : il ne resservira plus, il faudra attendre que de
nouveaux mois de données s'accumulent pour en refaire un (`config.json`).

Ce module ne contient aucun verdict sur une idée précise : il applique des
règles et écrit leurs chiffres. Chaque refus porte son motif.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ICI = Path(__file__).resolve().parent
DOSSIER = Path(os.environ.get("XAU_LABO_DIR", ICI.parent / "recherche"))

MAX_REGLAGES = 3          # règle projet : max 3 paramètres à la fois
MIN_TRADES = 30           # en dessous, aucune statistique ne veut rien dire
WR_ALERTE = 58.0          # règle projet : WR > 58 % = surapprentissage probable
N_TIRAGES_HASARD = 2000

# --------------------------------------------------------------------------- #
# Ce que le chercheur a le droit de régler. Rien d'autre.
# --------------------------------------------------------------------------- #
# Pour tester une idée qui demande du code (un nouveau filtre), on ajoute
# d'abord un réglage à `strategy_sweep.py` dont la valeur par défaut reproduit
# EXACTEMENT le comportement actuel, puis on l'inscrit ici. Le catalogue est la
# liste fermée qui empêche les « 36 000 paramètres ».
CATALOGUE: Dict[str, Dict[str, Any]] = {
    "TP1_MARGIN_ATR":     {"type": "float", "min": 0.0, "max": 1.5,
                           "sens": "marge (en ATR) entre le TP1 et le plus haut/bas H1"},
    "SL_MARGIN_ATR":      {"type": "float", "min": 0.0, "max": 1.0,
                           "sens": "marge (en ATR) du stop au-delà de l'Order Block"},
    "H1_SETUP_MAX_BARS":  {"type": "int", "min": 3, "max": 48,
                           "sens": "âge maximum du balayage H1, en bougies H1"},
    "M15_BREAK_MAX_BARS": {"type": "int", "min": 4, "max": 48,
                           "sens": "âge maximum de la cassure M15, en bougies M15"},
    "OB_LOOKBACK_BARS":   {"type": "int", "min": 3, "max": 30,
                           "sens": "recul maximum pour trouver l'Order Block"},
    "MIN_RR":             {"type": "float", "min": 0.0, "max": 4.0,
                           "sens": "R:R minimum exigé jusqu'au TP2 (0 = aucun)"},
    "MAX_DURATION_MIN":   {"type": "int", "min": 60, "max": 1440,
                           "sens": "durée maximum d'un trade, en minutes"},
    "TP1_CLOSE_RATIO":    {"type": "float", "min": 0.2, "max": 1.0,
                           "sens": "part de la position soldée au TP1"},
    "BE_AFTER_TP1":       {"type": "bool",
                           "sens": "stop remonté au prix d'entrée après le TP1"},
    "ENTREE_OB":          {"type": "choix", "valeurs": ["contact", "sortie"],
                           "sens": "entrée dès le contact de l'OB, ou à la première "
                                   "clôture M5 qui en ressort"},
}


# --------------------------------------------------------------------------- #
# Fichiers : config + carnet (versionnés dans le dépôt, dossier `recherche/`)
# --------------------------------------------------------------------------- #
def _chemin(nom: str) -> Path:
    return DOSSIER / nom


def lire_config() -> Dict[str, Any]:
    with open(_chemin("config.json"), encoding="utf-8") as f:
        return json.load(f)


def ecrire_config(cfg: Dict[str, Any]) -> None:
    _ecrire_json(_chemin("config.json"), cfg)


def lire_carnet() -> Dict[str, Any]:
    p = _chemin("carnet.json")
    if not p.exists():
        return {"hypotheses": [], "references": {}}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def ecrire_carnet(carnet: Dict[str, Any]) -> None:
    _ecrire_json(_chemin("carnet.json"), carnet)


def _ecrire_json(p: Path, data: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")
    os.replace(tmp, p)


def _maintenant() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _empreinte(obj: Any) -> str:
    brut = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(brut.encode("utf-8")).hexdigest()[:16]


def empreinte_code() -> str:
    """Empreinte des fichiers qui décident d'un résultat de test.

    Sert à savoir si la référence en cache est encore valable : si la
    stratégie ou le moteur de test a changé, l'ancienne référence ne décrit
    plus le même bot et doit être recalculée.
    """
    h = hashlib.sha256()
    for nom in ("strategy_sweep.py", "pretrain.py", "backtest.py", "strategy.py",
                "smc/candle_sweep.py"):
        p = ICI / nom
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Validation d'une hypothèse
# --------------------------------------------------------------------------- #
def _valider_reglages(reglages: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(reglages, dict) or not reglages:
        raise ValueError("Aucun réglage : une idée doit changer au moins un réglage.")
    if len(reglages) > MAX_REGLAGES:
        raise ValueError(f"{len(reglages)} réglages : la règle du projet en autorise "
                         f"{MAX_REGLAGES} au plus à la fois.")
    propres: Dict[str, Any] = {}
    for nom, val in reglages.items():
        if nom not in CATALOGUE:
            raise ValueError(f"Réglage « {nom} » hors catalogue. Réglages permis : "
                             + ", ".join(sorted(CATALOGUE)))
        spec = CATALOGUE[nom]
        if spec["type"] == "choix":
            if val not in spec["valeurs"]:
                raise ValueError(f"{nom} attend une de ces valeurs : "
                                 + ", ".join(spec["valeurs"]) + f" (reçu {val!r}).")
            propres[nom] = val
            continue
        if spec["type"] == "bool":
            if not isinstance(val, bool):
                raise ValueError(f"{nom} attend vrai/faux, reçu {val!r}.")
            propres[nom] = val
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{nom} attend un nombre, reçu {val!r}.")
        v = int(val) if spec["type"] == "int" else float(val)
        if spec["type"] == "int" and v != val:
            raise ValueError(f"{nom} attend un entier, reçu {val!r}.")
        if not (spec["min"] <= v <= spec["max"]):
            raise ValueError(f"{nom}={v} hors bornes [{spec['min']}, {spec['max']}].")
        propres[nom] = v
    return propres


def valeurs_actuelles() -> Dict[str, Any]:
    """Valeurs actuelles des réglages du catalogue (pour refuser un non-changement)."""
    import strategy
    import strategy_sweep
    out = {}
    for nom in CATALOGUE:
        mod = strategy_sweep if hasattr(strategy_sweep, nom) else strategy
        out[nom] = getattr(mod, nom, None)
    return out


def tests_du_mois(carnet: Dict[str, Any], jour: Optional[date] = None) -> int:
    jour = jour or datetime.now(timezone.utc).date()
    cle = jour.strftime("%Y-%m")
    return sum(1 for h in carnet["hypotheses"]
               if h.get("teste_le", "").startswith(cle))


def enregistrer(titre: str, source: str, raisonnement: str,
                reglages: Dict[str, Any], attendu: str) -> Dict[str, Any]:
    """Pré-enregistre une idée. Aucun test n'est lancé ici."""
    for champ, val in (("titre", titre), ("source", source),
                       ("raisonnement", raisonnement), ("attendu", attendu)):
        if not str(val).strip():
            raise ValueError(f"Champ « {champ} » vide : une idée sans {champ} "
                             "ne peut pas être enregistrée.")
    propres = _valider_reglages(reglages)
    actuelles = valeurs_actuelles()
    identiques = [k for k, v in propres.items() if actuelles.get(k) == v]
    if identiques:
        raise ValueError("Ces réglages ont déjà cette valeur dans le bot : "
                         + ", ".join(identiques) + ". L'idée ne changerait rien.")
    carnet = lire_carnet()
    for h in carnet["hypotheses"]:
        if h["reglages"] == propres:
            raise ValueError(f"Idée déjà au carnet sous {h['id']} "
                             f"({h['statut']}) : « {h['titre']} ».")
    num = len(carnet["hypotheses"]) + 1
    hyp = {
        "id": f"H-{num:03d}",
        "titre": titre.strip(),
        "source": source.strip(),
        "raisonnement": raisonnement.strip(),
        "attendu": attendu.strip(),
        "reglages": propres,
        "enregistre_le": _maintenant(),
        "statut": "enregistree",
    }
    hyp["empreinte"] = _empreinte({k: hyp[k] for k in
                                   ("titre", "source", "raisonnement", "attendu", "reglages")})
    carnet["hypotheses"].append(hyp)
    ecrire_carnet(carnet)
    return hyp


def _trouver(carnet: Dict[str, Any], hid: str) -> Dict[str, Any]:
    for h in carnet["hypotheses"]:
        if h["id"] == hid:
            return h
    raise KeyError(f"{hid} absent du carnet.")


# --------------------------------------------------------------------------- #
# Exécution des runs (walk-forward maison : on a besoin des trades un à un)
# --------------------------------------------------------------------------- #
def _charger(debut: str, fin: str, autoriser_synthetique: bool):
    from backtest import load_m5_data
    df = load_m5_data(debut, fin, symbol="XAUUSD")
    source = df.attrs.get("provider", "unknown")
    if source == "synthetic" and not autoriser_synthetique:
        raise RuntimeError(
            "Données synthétiques : le fournisseur réel n'a pas répondu (clé "
            "Twelve Data absente ou quota épuisé). Un test sur données inventées "
            "ne prouve rien, il est refusé. Lancer le labo sur le PC (là où est "
            "le fichier .env) ou ajouter la clé à l'environnement.")
    return df, source


def _decouper(debut: str, fin: str, n: int) -> List[tuple]:
    d0, d1 = date.fromisoformat(debut), date.fromisoformat(fin)
    seg = (d1 - d0).days // n
    out = []
    for k in range(n):
        a = (d0 + timedelta(days=k * seg)).isoformat()
        b = fin if k == n - 1 else (d0 + timedelta(days=(k + 1) * seg)).isoformat()
        out.append((a, b))
    return out


def lancer_periode(debut: str, fin: str, n_fenetres: int,
                   reglages: Dict[str, Any],
                   autoriser_synthetique: bool = False,
                   _run: Optional[Callable[..., Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Walk-forward sur [debut, fin] découpé en `n_fenetres`, en mode C.

    Même découpage et mêmes agrégats que `pretrain.run_walk_forward`, mais
    on garde le R de chaque trade (le walk-forward du dashboard les jette).
    """
    if _run is None:
        from pretrain import run_pretrain as _run
    brut, source = _charger(debut, fin, autoriser_synthetique)
    fenetres, r_tous, gagnes = [], [], 0
    for k, (a, b) in enumerate(_decouper(debut, fin, n_fenetres)):
        r = _run(start=a, end=b, symbol="XAUUSD", strategy_mode="C", reset=True,
                 extra_overrides=dict(reglages) or None, write_to_db=False,
                 _raw_data=(brut.loc[a:b], source))
        rs = [float(t.get("r_mult", 0.0)) for t in r.get("trades_log", [])]
        r_tous += rs
        gagnes += sum(1 for t in r.get("trades_log", []) if t.get("won"))
        fenetres.append({"fenetre": k + 1, "periode": f"{a} → {b}",
                         "n_trades": r.get("n_trades", len(rs)),
                         "pf": r.get("profit_factor", 0.0),
                         "wr": r.get("win_rate", 0.0)})
    pfs = [f["pf"] for f in fenetres if f["n_trades"] >= 5]
    return {
        "source": source,
        "fenetres": fenetres,
        "r": r_tous,
        "n_trades": len(r_tous),
        "wr": round(gagnes / len(r_tous) * 100, 1) if r_tous else 0.0,
        "pf_moyen": round(sum(pfs) / len(pfs), 3) if pfs else 0.0,
        "std_pf": round(statistics.stdev(pfs), 3) if len(pfs) >= 2 else 0.0,
        "pct_fenetres_ok": round(sum(1 for p in pfs if p > 1.0) / len(pfs) * 100, 1) if pfs else 0.0,
        "n_fenetres_valides": len(pfs),
    }


# --------------------------------------------------------------------------- #
# Statistiques
# --------------------------------------------------------------------------- #
def stat_t(r: List[float]) -> float:
    """t de Student de l'espérance par trade (en R) contre zéro."""
    if len(r) < 2:
        return 0.0
    sd = statistics.stdev(r)
    if sd == 0:
        return 0.0
    return statistics.mean(r) / (sd / math.sqrt(len(r)))


def seuil_bonferroni(n_essais: int, alpha: float) -> float:
    """z unilatéral exigé après `n_essais` idées testées sur la même période."""
    return statistics.NormalDist().inv_cdf(1 - alpha / max(1, n_essais))


def test_hasard(r_candidat: List[float], r_reference: List[float],
                n_tirages: int = N_TIRAGES_HASARD, graine: int = 12345) -> Optional[float]:
    """Part des sous-ensembles AU HASARD de la référence qui font au moins
    aussi bien que le candidat. `None` quand l'idée ne retire pas de trades
    (moins de 5 % de trades en moins) : le test ne s'applique pas."""
    n, N = len(r_candidat), len(r_reference)
    if n == 0 or N == 0 or n >= 0.95 * N:
        return None
    cible = statistics.mean(r_candidat)
    rng = random.Random(graine)
    mieux = sum(1 for _ in range(n_tirages)
                if statistics.mean(rng.sample(r_reference, n)) >= cible)
    return mieux / n_tirages


def juger(cand: Dict[str, Any], ref: Dict[str, Any], n_essais: int,
          alpha: float) -> Dict[str, Any]:
    """Applique les barrières. Renvoie chiffres + liste des motifs de refus."""
    motifs: List[str] = []
    alertes: List[str] = []
    r = cand["r"]
    esp = statistics.mean(r) if r else 0.0
    esp_ref = statistics.mean(ref["r"]) if ref["r"] else 0.0
    t = stat_t(r)
    z = seuil_bonferroni(n_essais, alpha)
    p_hasard = test_hasard(r, ref["r"])

    if cand["n_trades"] < MIN_TRADES:
        motifs.append(f"seulement {cand['n_trades']} trades (minimum {MIN_TRADES})")
    if cand["n_fenetres_valides"] < len(cand["fenetres"]):
        motifs.append(f"{len(cand['fenetres']) - cand['n_fenetres_valides']} fenêtre(s) "
                      "avec moins de 5 trades")
    if cand["pct_fenetres_ok"] < 75:
        motifs.append(f"PF > 1 dans {cand['pct_fenetres_ok']} % des fenêtres (règle : ≥ 75 %)")
    if cand["std_pf"] >= 0.30:
        motifs.append(f"écart-type du PF {cand['std_pf']} (règle : < 0.30)")
    if cand["pf_moyen"] <= ref["pf_moyen"]:
        motifs.append(f"PF moyen {cand['pf_moyen']} pas meilleur que la référence {ref['pf_moyen']}")
    if esp <= esp_ref:
        motifs.append(f"espérance {esp:+.3f} R/trade pas meilleure que la référence {esp_ref:+.3f}")
    if t < z:
        motifs.append(f"t = {t:.2f} sous la barre {z:.2f} exigée après {n_essais} idée(s) testée(s)")
    if p_hasard is not None and p_hasard > 0.05:
        motifs.append(f"le hasard fait aussi bien dans {p_hasard * 100:.1f} % des tirages "
                      "(limite 5 %) : le filtre ne sélectionne rien")
    if cand["wr"] > WR_ALERTE:
        alertes.append(f"WR {cand['wr']} % > {WR_ALERTE} % : signe classique de surapprentissage")
    return {
        "esperance_r": round(esp, 4),
        "esperance_r_reference": round(esp_ref, 4),
        "t": round(t, 3),
        "barre_t": round(z, 3),
        "n_essais": n_essais,
        "p_hasard": None if p_hasard is None else round(p_hasard, 4),
        "motifs_refus": motifs,
        "alertes": alertes,
        "verdict": "candidate" if not motifs else "rejetee",
    }


def _resume(run: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in run.items() if k != "r"}


# --------------------------------------------------------------------------- #
# Commandes
# --------------------------------------------------------------------------- #
def reference(carnet: Dict[str, Any], cfg: Dict[str, Any], autoriser_synthetique: bool,
              _run=None) -> Dict[str, Any]:
    """Run du bot actuel sur la période de développement, recalculé si le code a changé."""
    dev = cfg["periode_dev"]
    cle = f"{dev['debut']}_{dev['fin']}_{cfg['n_fenetres']}_{empreinte_code()}"
    refs = carnet.setdefault("references", {})
    if cle not in refs:
        refs.clear()   # une seule référence vivante : celle du code actuel
        refs[cle] = lancer_periode(dev["debut"], dev["fin"], cfg["n_fenetres"], {},
                                   autoriser_synthetique, _run)
        refs[cle]["calcule_le"] = _maintenant()
    return refs[cle]


def tester(hid: str, autoriser_synthetique: bool = False, _run=None,
           _jour: Optional[date] = None) -> Dict[str, Any]:
    cfg = lire_config()
    carnet = lire_carnet()
    hyp = _trouver(carnet, hid)
    if hyp["statut"] != "enregistree":
        raise ValueError(f"{hid} est déjà « {hyp['statut']} » : une idée ne se teste qu'une fois.")
    attendue = _empreinte({k: hyp[k] for k in
                           ("titre", "source", "raisonnement", "attendu", "reglages")})
    if attendue != hyp["empreinte"]:
        raise ValueError(f"{hid} a été modifiée après son enregistrement : test refusé.")
    deja = tests_du_mois(carnet, _jour)
    if deja >= cfg["budget_mensuel"]:
        raise RuntimeError(f"Budget du mois épuisé ({deja}/{cfg['budget_mensuel']} tests). "
                           "Chaque test en plus abaisse la fiabilité de tous les autres.")
    ref = reference(carnet, cfg, autoriser_synthetique, _run)
    dev = cfg["periode_dev"]
    cand = lancer_periode(dev["debut"], dev["fin"], cfg["n_fenetres"], hyp["reglages"],
                          autoriser_synthetique, _run)
    n_essais = 1 + sum(1 for h in carnet["hypotheses"]
                       if h.get("statut") not in ("enregistree",)
                       and h.get("periode_dev") == f"{dev['debut']} → {dev['fin']}")
    jugement = juger(cand, ref, n_essais, cfg["alpha"])
    hyp.update({
        "statut": jugement["verdict"],
        "teste_le": (_jour.isoformat() if _jour else _maintenant()),
        "periode_dev": f"{dev['debut']} → {dev['fin']}",
        "empreinte_code": empreinte_code(),
        "source_donnees": cand["source"],
        "resultat": _resume(cand),
        "reference": _resume(ref),
        "jugement": jugement,
    })
    ecrire_carnet(carnet)
    return hyp


def ouvrir_coffre(hid: str, autoriser_synthetique: bool = False, _run=None) -> Dict[str, Any]:
    cfg = lire_config()
    coffre = cfg["coffre"]
    if coffre.get("ouvert_par"):
        raise RuntimeError(f"Coffre déjà ouvert par {coffre['ouvert_par']} : ces mois ont "
                           "été vus. Un nouveau coffre ne se fait qu'avec des mois de données "
                           "postérieurs à " + coffre["fin"] + ".")
    carnet = lire_carnet()
    hyp = _trouver(carnet, hid)
    if hyp["statut"] != "candidate":
        raise ValueError(f"{hid} est « {hyp['statut']} » : seul une idée candidate "
                         "ouvre le coffre.")
    # Le coffre est marqué ouvert AVANT le run : un plantage en cours de route
    # ne doit pas permettre de le rouvrir après avoir entrevu un résultat.
    coffre["ouvert_par"] = hid
    coffre["ouvert_le"] = _maintenant()
    ecrire_config(cfg)
    ref = lancer_periode(coffre["debut"], coffre["fin"], 1, {}, autoriser_synthetique, _run)
    cand = lancer_periode(coffre["debut"], coffre["fin"], 1, hyp["reglages"],
                          autoriser_synthetique, _run)
    esp = statistics.mean(cand["r"]) if cand["r"] else 0.0
    esp_ref = statistics.mean(ref["r"]) if ref["r"] else 0.0
    pf = cand["fenetres"][0]["pf"] if cand["fenetres"] else 0.0
    motifs = []
    if cand["n_trades"] < 10:
        motifs.append(f"seulement {cand['n_trades']} trades dans le coffre (minimum 10)")
    if pf <= 1.0:
        motifs.append(f"PF {pf} dans le coffre (exigé > 1)")
    if esp <= esp_ref:
        motifs.append(f"espérance {esp:+.3f} R pas meilleure que la référence {esp_ref:+.3f}")
    hyp["coffre"] = {"periode": f"{coffre['debut']} → {coffre['fin']}",
                     "resultat": _resume(cand), "reference": _resume(ref),
                     "esperance_r": round(esp, 4), "esperance_r_reference": round(esp_ref, 4),
                     "motifs_refus": motifs}
    hyp["statut"] = "validee" if not motifs else "rejetee_au_coffre"
    ecrire_carnet(carnet)
    return hyp


def bilan() -> Dict[str, Any]:
    cfg, carnet = lire_config(), lire_carnet()
    compte: Dict[str, int] = {}
    for h in carnet["hypotheses"]:
        compte[h["statut"]] = compte.get(h["statut"], 0) + 1
    return {"config": cfg, "tests_ce_mois": tests_du_mois(carnet), "statuts": compte,
            "hypotheses": [{"id": h["id"], "titre": h["titre"], "statut": h["statut"],
                            "reglages": h["reglages"],
                            "motifs_refus": h.get("jugement", {}).get("motifs_refus")}
                           for h in carnet["hypotheses"]]}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Labo de recherche de la stratégie C")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("enregistrer", help="pré-enregistrer une idée (fichier JSON)")
    e.add_argument("fichier", help="JSON : titre, source, raisonnement, reglages, attendu")
    t = sub.add_parser("tester", help="tester une idée enregistrée")
    t.add_argument("id")
    c = sub.add_parser("coffre", help="ouvrir le coffre pour une idée candidate (une seule fois)")
    c.add_argument("id")
    sub.add_parser("bilan", help="résumé du carnet")
    sub.add_parser("catalogue", help="réglages permis et valeurs actuelles")
    for p in (t, c):
        p.add_argument("--synthetique", action="store_true",
                       help="autoriser les données synthétiques (essai du labo seulement)")
    a = ap.parse_args(argv)
    if a.cmd == "enregistrer":
        with open(a.fichier, encoding="utf-8") as f:
            d = json.load(f)
        out = enregistrer(d["titre"], d["source"], d["raisonnement"], d["reglages"], d["attendu"])
    elif a.cmd == "tester":
        out = tester(a.id, a.synthetique)
    elif a.cmd == "coffre":
        out = ouvrir_coffre(a.id, a.synthetique)
    elif a.cmd == "catalogue":
        act = valeurs_actuelles()
        out = {k: {**v, "actuel": act.get(k)} for k, v in CATALOGUE.items()}
    else:
        out = bilan()
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ICI))
    sys.exit(main())
