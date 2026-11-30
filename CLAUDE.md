# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

XAU/USD (Gold) scalping bot trading London (8–12h CET) and NY (14–18h CET) sessions only. Multi-timeframe strategy: H1 bias → M15 confirmation → M5 entry. Deployed on Railway; frontend served via nginx inside the same Docker build.

## Commands

```bash
# Install everything
make install          # pip install -r requirements.txt + npm install in frontend/

# Run locally (two terminals)
make backend          # uvicorn backend/main:app --reload --port 8000
make frontend         # vite dev server on :5173, proxies /api and /ws to :8000

# Tests (always use synthetic data, no network needed)
make test             # pytest backend/tests -q
XAU_DATA_PROVIDER=synthetic python -m pytest backend/tests/test_strategy.py -q  # single file
XAU_DATA_PROVIDER=synthetic python -m pytest backend/tests -k "test_risk" -q     # single test

# Docker (full stack)
make docker-up        # builds and starts backend + frontend via docker-compose
make docker-down

# Utilities
make clean            # removes __pycache__, .pyc, SQLite DB
python backend/news_filter.py   # print today's economic calendar
python backend/backtest.py      # quick 45-day backtest with summary
```

## Architecture

### Signal Pipeline (`strategy.py → evaluate()`)

The 10-stage filter runs in strict order — a rejection at any stage short-circuits the rest:

1. Bad timing (Mon < 10h, Fri > 16h CET)
2. Session gate (London 8–12h, NY 14–18h CET)
3. H1 EMA200 bias — NEUTRAL if EMA50 and EMA200 disagree
4. M15 EMA9/21 trend + RSI 35–65
5. M5 ATR ≥ 3.0 (volatility gate)
6. H1 ADX ≥ 28 (trend strength — LONG et SHORT identique)
7. M5 EMA9 alignment (adaptive tolerance)
8. M5 RSI momentum (LONG > 49, SHORT < 57)
9. VWAP alignment (close ≥ VWAP for LONG, ≤ VWAP for SHORT)
10. Candle patterns — soit 1 pattern fort (ancre, weight ≥ 0.85) soit 2+ patterns (sum ≥ 1.0 LONG / 1.5 SHORT) — ancre (ema9_pullback ou micro_breakout) toujours requise

### Trade Management

- TP1 = 0.7R → exits 50% of position (pas de déplacement SL après TP1)
- TP2 = 1.8R → exits remaining 50%
- SL = dernier swing low/high M5 (lookback=10), plafonné à 1.4×ATR; pas de déplacement après TP1; timeout at 45 minutes. **SL sous mèche pattern testé → rejeté** (PF 1.36→1.26, SL direct 34.5→36.2% — l'or chasse les mèches avant de partir)
- **Early exit à 15 min** : si MFE < 0.2R après 3 bougies M5, sortie au prix actuel. Convertit les −1.4R (trades sans conviction) en petites pertes ~−0.3R.
- Risk: 5% capital per trade (configurable), max 4 trades/day, daily stop at −2%

### Data Flow

```
data_provider.py  →  broker.py (M5 OHLCV, yfinance GC=F)
                  →  strategy.py (multi-TF indicators)
                  →  risk_manager.py (position size)
                  →  broker.py (PaperBroker or MT5Broker)
                  →  database.py (SQLite)
                  →  main.py (WebSocket broadcast)
```

`data_provider.py` tries providers in order: Twelve Data → Polygon → Alpha Vantage → yfinance → synthetic fallback. Tests always force `XAU_DATA_PROVIDER=synthetic` (set in `conftest.py`).

### Pre-training (`pretrain.py`)

Bar-by-bar historical replay that trains the ML gate offline before live trading. Runs **without** the ML gate (so win-rate reported is the raw signal quality). Uses realistic lot sizing matching the live formula: `volume = capital × risk_pct% / (SL_dist × contract_size)`. Supports `strategy_mode="A"` (EMA/pattern) and `strategy_mode="B"` (ICT) — the dashboard automatically passes the current active strategy. Always re-run with `reset=True` after any strategy or feature change.

### Backend Entry Point (`main.py`)

FastAPI app with a background asyncio trading loop. Key endpoints:

| Endpoint | Purpose |
|----------|---------|
| `GET /api/state` | current bot state snapshot |
| `GET /api/chart?tf=M5\|M15\|H1` | OHLCV + indicator data |
| `GET /api/levels?symbol=&tf=` | niveaux en chiffres à recopier dans MT5 (déclenchement manuel, hors boucle de trading) |
| `GET /api/trades?scope=today\|all` | trade history + equity curve |
| `GET /api/trades/report?symbol=` | rapport historique filtré par symbole (XAUUSD/EURUSD) |
| `GET/POST /api/settings` | read / update bot config (stored in SQLite key-value) |
| `POST /api/bot/toggle` | pause / resume |
| `POST /api/mode` | switch paper ↔ live (requires double confirmation) |
| `POST /api/backtest` | trigger backtest run |
| `GET /api/report/weekly?week=0&symbol=` | rapport hebdomadaire (week=0 = cette sem., -1 = préc.) |
| `GET /api/report/monthly?month=0&symbol=` | rapport mensuel (month=0 = ce mois) |
| `GET /api/live-agent` | statut agent adaptatif live (RSI, ADX courants) |
| `POST /api/live-agent/params` | forcer des paramètres (annuler ajustement automatique) |
| `WebSocket /ws` | real-time state stream to dashboard |

### Frontend (`frontend/src/`)

- **Or seul, stratégie C (30/11/2026, demande de Cyril : « laisse que la C »)** : `active_markets = ["XAUUSD"]` (défaut + migration unique `_migration_or_seul_c` dans `database.init_db`) ; l'ES et l'EUR/USD (stratégie B) ne sont plus chargés par la boucle. Un trade paper resté ouvert sur un marché coupé est clôturé au démarrage au prix d'entrée (`exit_reason="marche_desactive"`, P&L 0). Le walk-forward automatique (`wf_monitor.maybe_run`) est débranché : il rejouait la A. Les modules A/B/ES restent dans le dépôt (pretrain, tests) mais plus rien en live ni dans l'interface. Pour remettre un marché : l'ajouter à `active_markets` dans les réglages.
- **Dashboard.jsx** — seule page (XAU/USD). `DashboardES.jsx`, `ScannerPage.jsx` et `BacktestPanel.jsx` supprimés. **Nettoyée le 30/11/2026 à la demande de Cyril** : tout ce qui servait l'ancienne stratégie A a été retiré de l'interface (jauges RSI M5/M15/ATR, conditions d'entrée A, EMA / S-R / OB de la A sur le graphique, scanner SMC et sa page, « Niveaux à tracer MT5 », prétrain/walk-forward/Optuna/robustesse, WF auto, audit pendant un test, rapports historique/hebdo/mensuel, diagnostics sur l'historique réel, agents adaptatif/IA/RL, corrélations, Fed, boutons de test pipeline). Les endpoints backend existent toujours ; seule l'interface ne les appelle plus. Reste :
  - Bandeau du haut (prix, trade en cours, P&L, trades du jour) ; badge Telegram + bouton « Tester » (`POST /api/telegram/test`)
  - **Trade en cours** juste sous le bandeau, toujours visible (« aucun » sinon)
  - Graphique + étapes de la C en français (`C_MOTIFS`) ; « Où en est la stratégie C ? » lit `mkt.loop_gate` (copie du motif de boucle hors du dict `conditions` de la A) et la trace `sweep_c`, jamais les motifs de la A
  - Statut bot + `bot_status_reason` ; paramètres de risque. Plus de grille d'heures bloquées ni de bouton 24/7 : la C ne les lit pas
  - « Tester la stratégie C » : seul outil de test gardé, walk-forward 4 fenêtres / 24 mois en `strategy_mode="C"`, critère de robustesse affiché
  - Historique du jour + équité, alertes, actualités
- **LoginPage.jsx** — JWT auth (token stored in localStorage)
- Vite dev server proxies `/api` and `/ws` to `:8000`; production nginx does the same

### Deployment

**État au 30/11/2026 : plus aucun hébergement.** Le projet Railway a été supprimé par Cyril le 28/11/2026 et la VM Oracle n'a pas été mise en place. Le bot tourne uniquement **à la demande sur le PC Windows de Cyril** (`Lancer le bot.bat` à la racine → `deploy/windows/lancer.py`, guide `deploy/windows/GUIDE.md`) : venv Python 3.12 dans `.venv` (numpy 1.26.4 n'a pas de wheel 3.13), `npm run build` refait seulement si `frontend/` change (empreinte dans `frontend/dist/.empreinte`), uvicorn sur **127.0.0.1:8000** qui sert API + `frontend/dist`, base `%LOCALAPPDATA%\bot-trading\xau_bot.db` (hors OneDrive : le Bureau de Cyril est synchronisé et OneDrive provoquait « disk I/O error » ; recopiée une fois depuis `backend/xau_bot.db`). Le lanceur remet `mode` à `paper` dans la base à chaque démarrage. `.env` créé au premier lancement : il **remplace** les lignes de `.env.example` au lieu d'ajouter en fin, car les chargeurs de `auth.py`/`data_provider.py` gardent la première occurrence (`setdefault`). Les sections Railway/Oracle ci-dessous restent valables si on rehéberge un jour.

Railway auto-deploys from `main` via nixpacks. Build: Python 3.12 venv + `npm run build` in `frontend/`. Start: `uvicorn --app-dir backend main:app`. Frontend static files are served by nginx inside the frontend container; nginx also reverse-proxies `/api/` and `/ws` to the backend container.

**VM Oracle Cloud Always Free (`deploy/oracle/`, novembre 2026)** — alternative gratuite à Railway. Une seule image (`deploy/oracle/Dockerfile`, même build que nixpacks : Python 3.12 + `npm run build`, uvicorn sert l'API et `frontend/dist`) + Caddy pour le HTTPS automatique sur `<ip>.sslip.io`. La base SQLite vit sur le disque de la VM (`XAU_DATA_DIR`, défaut `/var/lib/xau-bot`, monté sur `/data`). `install.sh` installe Docker, ouvre 80/443 dans iptables (les images Ubuntu d'Oracle bloquent tout sauf SSH), récupère les variables collées depuis le Raw Editor Railway, refuse un mot de passe vide ou `changeme`, génère `AUTH_SECRET`. Un cron (`update.sh --auto`, toutes les 5 min) reconstruit le bot quand `main` bouge : c'est lui qui remplace l'auto-déploiement Railway. Le `docker-compose.yml` de la racine (backend + frontend nginx séparés) reste celui du dev local.

After merging to `main`:
1. Wait ~2–3 min for Railway deploy (VM Oracle : jusqu'à 5 min de délai du cron + le temps du build)
2. Re-run pretrain (with `reset=True`) if filters or ML features changed
3. Monitor WR/PF in the "Statut bot" panel

## Key Architecture Decisions

- **LLM Gate supprimée** (juillet 2026) — ajoutait une latence API Anthropic externe dans la boucle de trading, pouvait bloquer silencieusement des signaux. Fichier `llm_gate.py` conservé mais non importé.
- **Agent adaptatif live — ajustement automatique DÉSACTIVÉ (août 2026)** (`live_agent.AUTO_ADJUST_ENABLED = False`). Il ajustait 4 paramètres tous les 10 trades sur un WR glissant de 20 trades — erreur-type ±11 points, donc il réagissait au bruit environ une évaluation sur cinq, et dépassait le maximum de 3 paramètres simultanés fixé par les règles anti-overfitting ci-dessous, sans aucune validation walk-forward. Surtout, son `_load()` retenait la valeur **la plus permissive** entre la valeur sauvegardée et le défaut module (`min()` pour les seuils plancher) : un desserrage était donc **irréversible**, aucun redémarrage ne le rattrapait. Effet constaté — `strategy.ADX_MIN` bloqué à **20** pendant des semaines alors que le code déclarait 28, sans alerte (`_near_bound` ne se déclenche qu'à 18). Bilan : un seul ajustement en plus d'un mois, pour cette divergence. L'agent ne fait plus que compter les trades et gérer la sortie de `BOOTSTRAP_MODE` ; il n'écrit plus jamais dans `strategy` de lui-même. Le forçage manuel (`force_params`, dashboard) reste actif — action humaine explicite et tracée — mais **ne survit pas à un redéploiement** : pour rendre une valeur permanente, l'écrire dans `strategy.py`.
- **Agents autonomes désactivés** (juillet 2026) — `researcher_agent.py` (grid-search RSI/ADX sur 1 mois de backtest **in-sample seul**, appliqué au live toutes les 4h sans walk-forward — violait directement les règles anti-overfitting ci-dessous) et `adaptive_agent.py` (LLM Claude Haiku en boucle toutes les 6h, faisait doublon avec `live_agent.py` sur les mêmes paramètres, avec des bornes différentes — même risque que le LLM Gate déjà retiré). Les trois agents modifiaient `strategy.RSI_M5_LONG_MIN`/`RSI_M5_SHORT_MAX`/`ADX_MIN` sans coordination ni verrou entre eux, ce qui rendait toute dérive impossible à expliquer. Fichiers conservés mais non importés dans `main.py`. Seul `live_agent.py` reste actif.
- **Labo de recherche de la stratégie C (`backend/labo_recherche.py`, skill `.claude/skills/chercheur-strategie-c`, 30/11/2026)** — demandé par Cyril (« un agent qui essaie plein de combines »), conçu à l'opposé de `researcher_agent`/LLM Gate : **hors ligne, jamais importé par `main.py`**, aucune écriture dans le bot hors d'un test. Une idée = au plus 3 réglages pris dans `CATALOGUE` (liste fermée), **pré-enregistrée** dans `recherche/carnet.json` avec source/raisonnement/attendu et empreinte avant tout test ; testée en walk-forward 4 fenêtres sur `periode_dev` (`recherche/config.json`) contre la référence (bot actuel, recalculée quand `empreinte_code()` change). Barrières : règles projet (PF>1 ≥ 75 %, std_pf<0.30), ≥ 30 trades, meilleure que la référence en PF moyen ET en espérance R, t de l'espérance ≥ z de **Bonferroni** Φ⁻¹(1−α/N) (N = idées déjà testées sur la période : 1.64 → 2.58 à la 10e), **test du hasard** pour les filtres (2 000 sous-ensembles aléatoires de la référence), budget mensuel. Une `candidate` peut ouvrir **une seule fois** le coffre (6 derniers mois jamais vus), marqué ouvert avant le run. Refuse les données synthétiques. `pretrain.trades_log` porte désormais `r_mult` (P&L / risque engagé). **Correctif lié** : les réglages de la C n'étaient appliqués par aucun walk-forward — `evaluate_sweep` figeait ses défauts à l'import et `run_pretrain` ne faisait `setattr` que sur `strategy`/`strategy_ict` ; les défauts sont maintenant lus à l'appel et les clés `extra_overrides` présentes dans `strategy_sweep` y sont appliquées puis restaurées. Première idée au carnet : `ENTREE_OB="sortie"` (entrée à la première clôture M5 qui ressort de l'OB, idée de Cyril) ; défaut `"contact"`, comportement inchangé.
- **BacktestPanel removed from nav** — only the pretrain panel is exposed in the dashboard
- **Fenêtre du contexte live = `CONTEXT_BARS_M5` (5000 bougies M5)** — les frames M15/H1/H4 sont resamplées depuis cette série, donc c'est elle qui fixe leur longueur. À 500 bougies (ancienne valeur) le live n'avait que ~43 bougies H1 : `ema()` étant un `ewm(span=200)` sans `min_periods`, ~65% de l'« EMA200 H1 » n'était que sa valeur d'amorce, alors que le biais H1 (EMA50 vs EMA200) et `TREND_BIAS_DISTANCE` en dépendent. Le pretrain/walk-forward resample toute la période et obtient des milliers de bougies H1 — **live et backtest ne calculaient donc pas le même biais**, piste sérieuse pour l'écart PF live vs walk-forward. Aucun appel API supplémentaire (`MarketData._fetch()` récupérait déjà une série longue), +4.6 ms/tick. H4 reste à ~109 bougies (33% d'amorce) mais `H4_TREND_FILTER_ENABLED=False` le tient hors du chemin de décision. Le nombre de bougies H1 est exposé dans `snapshot["context_bars"]` et affiché dans « Conditions d'entrée » — en dessous de `H1_BARS_MIN_RELIABLE` (250) une alerte est levée, **sans jamais bloquer le trading** (une coupure fournisseur ne doit pas arrêter le bot en silence).
- **Jeux de timeframes (`pretrain.TIMEFRAME_SETS`)** — `"M5"` (défaut, comportement inchangé) et `"H1"` (sonde : entrée H1, confirmation H4, biais Daily). Sélectionnable dans le panel walk-forward. Le `base` est demandé **nativement** au fournisseur via `load_m5_data(interval=...)` — l'historique M5 de Twelve Data s'arrête vers 2022, donc un backtest H1 sur une décennie est impossible en resamplant. Les constantes en minutes (`MAX_TRADE_MINUTES`, `EARLY_EXIT_MINUTES`) sont multipliées par `scale`, celles en prix (`ATR_MIN`) par `√scale` (l'amplitude croît en √T), puis **restaurées** dans le `finally` commun. `_try_exit` porte `bar_minutes` sur le trade au lieu des 300 s codées en dur. Motivation : la friction passe de ~4 % du R en M5 à ~1 % en H1, mais il y a 12× moins de trades — le passage n'est gagnant que si le signal est intrinsèquement meilleur, ce que seul ce test tranche.
- **Couverture d'une plage : tolérance de bord** (`data_provider._coverage_ok`) — le marché étant fermé le week-end, une plage lundi→dimanche plafonne à 179j/181j (98.9 %), sous le seuil de 99 %, ce qui faisait rejeter un fetch complet et basculer en silence sur le repli synthétique. Tolérance **doublement bornée** : au plus un week-end manquant (2 jours) ET couverture ≥ 98 %, pour qu'un déficit de 2 jours sur 51 (96 %) reste rejeté.
- **Dimensionnement du SL testable** — `SL_ATR_MULT` (1.8), `SL_ATR_MULT_HIGH` (2.0), `SL_MIN_ATR_MULT` (1.2) exposés en overrides walk-forward. Motivation : le MFE médian s'écrase quand l'horloge ralentit (1.4–1.7R en M5 contre 0.75–0.92R en H1) — le SL s'élargit avec l'ATR mais le mouvement qui suit ne suit pas proportionnellement.
- **`_diag_mae_distribution()` ne produit AUCUNE espérance, volontairement.** `MAE ≥ f` équivaut exactement à « le prix a atteint f×R contre nous », donc le taux de touche d'un SL candidat est exact. Mais **MAE et MFE ne sont pas ordonnés** : on ignore si un trade tué par un SL resserré avait déjà encaissé TP1. Toute formule d'espérance bâtie dessus serait fausse — c'est l'erreur commise sur `_diag_mfe_distribution`, dont le `−1R` pour tout trade n'atteignant pas TP2 ignorait les sorties intermédiaires (timeout, early exit) et **inversait la conclusion** : elle annonçait TP2=1.0R 35× meilleur que 1.8R, le walk-forward a donné PF 0.93 contre 1.03. Ce tableau sert à choisir les valeurs à tester, jamais à prédire leur résultat.
- **`data_provider.market_symbol()` lève sur un symbole inconnu** au lieu du repli muet `MARKET_SYMBOLS.get(symbol, <XAUUSD>)`. Un walk-forward lancé sur `"ES"` (absent de `MARKET_SYMBOLS`, l'ES passant par le proxy SPY de `pretrain_es`) chargeait des données XAU/USD et les présentait comme de l'ES, sans erreur ni avertissement.
- **Définitions du scanner SMC alignées sur l'indicateur d'écran (`smc/config.py`)** — un scanner qui ne désigne pas les mêmes zones que celles qu'on voit sur le graphique ne sert à rien, et l'écart ne se voit pas : les deux affichages ont l'air de fonctionner. Trois définitions divergeaient. `PIVOT_MODE="rolling"` : un swing haut n'exige rien à sa gauche (seules les n bougies suivantes comptent) et les pivots **alternent strictement** haut/bas ; mesuré sur 7 marches aléatoires de 800 bougies à corps réel, 0 à 19 % de pivots en moins que la fractale symétrique, jamais plus. `OB_STYLE="leg_extreme"` : l'Order Block est la bougie la plus **extrême** de la jambe swing→cassure, zone = sa bougie **entière** (mèche comprise) — mesuré, les deux définitions désignent une bougie **différente dans 67 % des cassures** (195 OB), et la zone est en médiane 74 % plus haute. `OB_MAX_HEIGHT_ATR=3.0` : filtre qui **manquait**, une zone de 4 ATR impose un risque de 4 ATR pour une cible qui ne grandit pas avec elle, donc un R:R mécaniquement faux ; il agit *pendant* le choix de la bougie, de sorte qu'une bougie aberrante fait remonter la suivante au lieu d'annuler l'OB. Les anciennes définitions restent accessibles (`style=`, `mode=`). **Rien de tout ceci n'est encore vérifié contre une capture d'écran réelle** — c'est le test d'acceptation qui reste à faire, et aucune valeur prédictive n'est affirmée nulle part.
  - Piège de protocole rencontré deux fois, à ne pas refaire : une fixture dégénérée **inverse la conclusion**. Sur une série où `open == close`, les deux modes de pivot paraissent équivalents (première mesure, fausse) ; sur des bougies calmes **strictement identiques**, aucun plus-bas n'est strictement inférieur au suivant, la détection de jambe ne bascule jamais et la fixture « prouve » une absence de signal qui ne vient que de sa propre platitude. D'où `_respire()` dans les tests, à côté de `_calm()` qui reste plat pour les tests d'entrée dégénérée.
- **Panneau « Niveaux à tracer — MT5 » (`levels.py`, `GET /api/levels`)** — aide au tracé manuel, hors boucle de trading : aucun signal, aucun score, aucune espérance. Déclenché par un bouton, jamais rafraîchi seul. Il n'utilise **pas** `strategy.find_order_blocks` (le détecteur du graphique), qui accepte toute bougie rouge suivie d'une verte avec 0.5×ATR d'impulsion **sans vérifier la mitigation** — d'où les 5-7 zones empilées dont la plupart ont déjà été traversées ; il appelle `strategy_ict._find_order_blocks` avec `require_bos=True` (nouveau paramètre facultatif, `None` = suivre `OB_REQUIRE_BOS`, donc chemin live inchangé) et plafonne à 2 zones par côté, les plus proches du prix, en écartant celles que le prix a déjà dépassées. Le compte de touches d'un S/R est un **nombre de contacts distincts**, pas de bougies : à 0.5×ATR de tolérance, un range affichait « 28 touches » pour un niveau visité une fois. Un niveau à moins d'une tolérance du prix est écarté (on est dessus). Le canal est marqué `fiable: False` sous 2 contacts par bord — deux parallèles calées sur les extrêmes encadrent le prix **par construction**, seules les touches disent s'il existe (même convention que les niveaux censurés de la distribution du MFE).
- **Fenêtres du panneau « Niveaux » volontairement découplées** — `SR_LOOKBACK` (400) ≫ `CHANNEL_LOOKBACK` (120). Le canal décrit le mouvement en cours ; un support reste un support à 300 bougies. Tant que les deux partageaient 120 bougies, un prix atteignant l'extrême de la fenêtre n'avait plus **aucun** niveau d'un côté par construction — le panneau se taisait exactement au moment où l'on cherche le niveau suivant (constaté en live : or à 4380, « aucun support », prix à 0.5 % de la hauteur du canal). `OB_LOOKBACK_BARS` passe de 60 à 150 pour la même raison. Chaque côté vide renvoie désormais **son motif** (`sr_notes`, `ob_notes`) : « le prix est au plus bas des N bougies » est une information, un blanc se lit comme une panne, et « aucune zone détectée » vs « toutes déjà dépassées par le prix » sont deux situations opposées.
- **Fibonacci du panneau « Niveaux » (`levels.fibonacci`)** — le seul vrai choix d'un Fib est le segment ; les ratios ne se discutent pas et les prix en découlent. Il est pris **mécaniquement** (plus haut et plus bas de `FIB_LOOKBACK`, dans l'ordre chronologique) pour être reproductible à l'identique dans MT5, et le segment retenu est renvoyé en clair (dates + prix des deux extrémités) pour qu'on voie immédiatement s'il faut ignorer le bloc. Une seule formule, `prix(r) = fin − r × (fin − départ)` : `r=1` retombe sur l'origine, `r>1` la dépasse — exactement les niveaux > 100 % de l'outil MT5, donc pas de seconde convention « extension » à côté. Refusé sous `FIB_MIN_LEG_ATR` (1.5×ATR) : en range les sept niveaux seraient séparés par moins d'une mèche. **Aucune valeur prédictive n'est affirmée** — rien dans ce dépôt n'a jamais validé Fibonacci sur l'or. Le seul chiffre mesuré est le nombre de contacts distincts **depuis la fin de la jambe** (les compter pendant la jambe ferait passer un niveau traversé une fois en montant pour un niveau respecté) ; un test interdit toute clé d'espérance ou de probabilité, pour la raison qui a fait retirer celle du MFE.
- **Synthetic data** uses `vol=0.0004` (realistic for XAU/USD) — avoid drawing conclusions from synthetic backtest results
- **Volume filter removed** — unreliable across data sources
- **RSI M15** : zone 30/70 (était 35/65 — assoupli pour éviter blocage en oversold/overbought modéré)
- **RSI M5 LONG** : 49 (was 46 → agent adaptatif a validé 49 en live)
- **RSI M5 SHORT** : 57
- **Pattern floor 0.67** blocks patterns that lose 67%+ of the time (was 0.65 → 0.67)
- **TREND_BIAS_DISTANCE = 0.3 ATR H1** blocks SHORT when price > EMA200 + 0.3×ATR and LONG when price < EMA200 − 0.3×ATR
- **EMA200_MIN_DIST supprimé** : entrée AT EMA200 valide en scalp M5 avec pattern + VWAP
- **BAD_HOURS_CET = {8, 10}** : 8h London open (manipulation pre-session) + 10h CET (WR 38% / 37 trades)
- **ADX_MIN = 20** — valeur que le live appliquait **réellement** (imposée par l'agent adaptatif, cf. ci-dessus), désormais déclarée explicitement dans `strategy.py`. Le code affichait 28 sans l'appliquer. C'est aussi la valeur de `_PRETRAIN_OVERRIDES`, donc celle sous laquelle la baseline walk-forward (PF 0.91) a été mesurée. **20 vs 28 est une question ouverte à trancher en walk-forward** — pas un effet de bord d'un correctif.
- **Mode momentum fort supprimé** : ADX H1 > 35/40 → 1 pattern testé → PF 1.34 vs 1.42, rejeté. Toujours 2 patterns requis.
- **MAX_TRADE_MINUTES = 75** (30 → 45 → 75) — more time for TP targets to be reached. Attention : la boucle de trading **suspend toute la gestion de position** tant que le fournisseur de données est en repli synthétique (`main.py`, `continue` avant « Manage open position », pour ne jamais fermer sur un prix simulé). Le timeout n'est pas raté mais différé — la durée réelle d'un trade peut donc dépasser 75 min de la durée de la coupure. Mesurable via `GET /api/diagnostics/real-trades-duration`.
- **TP1 = 0.7R** (`TP1_R`), **TP2 = 1.8R** (`TP2_R`), fraction soldée à TP1 = 0.5 (`TP1_CLOSE_RATIO`), BE après TP1 (`BE_AFTER_TP1`) — c'étaient des littéraux codés en dur, donc **la seule partie de la stratégie qu'aucun walk-forward ne pouvait tester**. Désormais constantes, exposées en overrides walk-forward, valeurs par défaut inchangées. Motivation : sur 2 567 trades sans filtres de seuil, WR > 50 % mais PF < 1 dans les 4 fenêtres — les entrées sélectionnent, la géométrie des sorties perd (un gagnant type rapporte `TP1_R × ratio`, un perdant coûte 1R).
- **Niveau de TP2 : lisible dans la distribution du MFE, sans relancer de run** (`pretrain._diag_mfe_distribution()`). `mfe_r` étant le maximum atteint en faveur avant sortie, `P(MFE ≥ x)` **est** le taux de touche d'un TP placé à x, à SL identique. Espérance de la seconde moitié pour un TP2 candidat : `E(x) = p(x)·x − (1−p(x))`. **Censure** : un trade clôturé à TP2 n'enregistre jamais de MFE au-delà, donc les niveaux > `TP2_R` du run sont des planchers (marqués `fiable: False`, grisés au dashboard). Pour explorer plus loin, relancer avec `TP2_R` élevé (ex. 10) et `BE_AFTER_TP1=false`.
- **Retirer le BE après TP1 n'est gagnant que si `p(TP2 | TP1) > 1/(TP2_R+1)`** ≈ 35.7 % par défaut. Le seuil ne dépend ni de `TP1_R` ni de la fraction soldée (le gain encaissé à TP1 est acquis dans les deux scénarios). Mesuré par `pretrain._diag_tp1_to_tp2()` et affiché sur chaque fenêtre walk-forward — à consulter **avant** de lancer un test de cette famille.
- **SL → entrée (BE 0R) après TP1** — déplacé à l'entrée sur les bougies suivantes (pas de vérification intrabar). Pire cas : +0.7R×50% + 0×50% = +0.35R net. À comparer via pretrain avec "pas de déplacement" (−0.35R pire cas mais plus de trades TP2).
- **Strategy B (EUR/USD) Order Block only** (June 2026) : biais H1 (EMA50 vs EMA200) + ADX H1 ≥ 20 + OB M5 non mitiguée + retest → TP1=0.7R, **TP2=1.0R** (était 1.8R, quasi jamais atteint sur les rebonds OB EUR/USD — abaissé le 13/07, PR #243). Supprimé : AMD, FVG, Asian range, sweep, accumulation.
- **Strategy A (XAU/USD)** : EMA/patterns — **plus branchée sur l'or en live** depuis le passage à la C (reste testable en pretrain via `strategy_mode="A"`)
- **Strategy C (XAU/USD, live)** : balayage/récupération D1→H1→M15 (`strategy_sweep.py`), `MARKET_CONFIG["XAUUSD"]["default_strategy"]="C"`. **Aucun walk-forward ne l'a validée** — décision humaine explicite. Hors filtres session et macro (le macro jugeait sur le biais EMA H1 de la A, d'accord avec le sens de la C 30 % du temps seulement) ; le filtre actualités et le risk manager s'appliquent. Entrée = prix courant (ordre au marché en live, même prix en pretrain). Le dashboard ne garde que le walk-forward en mode C sur l'or (panneau « Tester la stratégie C »). Retour à la A = remettre `"A"` sur la ligne `default_strategy`. **Graphique** : `/api/chart` renvoie `sweep_c`, la trace étape par étape de `evaluate_sweep(..., _trace=)` appelée sur les mêmes données que la boucle live (PDH/PDL, niveau H1 balayé, cassure M15, Order Block, entrée/SL/TP1/TP2, `bloque_a` = motif de l'étape bloquante). Le dashboard la dessine et liste les étapes sous le graphique ; le détecteur d'OB de la A n'est pas affiché pour la C. Critères seulement, aucun verdict.
- **Strategy B (EUR/USD)** : Order Block M5 via `strategy_ict.py` — **plus tradée depuis le 30/11/2026** (EURUSD retiré de `active_markets`)
- **ATR M5 pour EUR/USD** : `snapshot()` utilise 5 décimales pour `atr_m5` et `atr_avg` (ATR EUR/USD ≈ 0.0003 — 3 décimales donnait 0.0). `AtrGauge` adapte automatiquement l'affichage (< 1 → 5 décimales).
- **Rapports hebdo/mensuel** : `entry_time` est comparé via `substr(entry_time, 1, 10)` en SQLite (comparaison lexicographique sur YYYY-MM-DD uniquement — robuste aux formats avec/sans microsecondes ou timezone). Les effects React ont un `setInterval(30s)` pour retry automatique.
- `MT5Broker` in `broker.py` requires MetaTrader5 (Windows only, manual install); `PaperBroker` is the default everywhere else

## Règles anti-overfitting (OBLIGATOIRES)

Toute modification de paramètre stratégie (RSI, ATR, ADX, TREND_BIAS_DISTANCE, patterns, TP/SL…) **doit être validée en walk-forward avant merge**. Le pretrain in-sample seul ne prouve rien.

### Workflow obligatoire pour chaque changement

1. **Proposer** le changement avec une hypothèse claire ("RSI 48 → filtre les LONG à momentum faible")
2. **Tester en pretrain 6M** → noter PF et WR in-sample
3. **Lancer le walk-forward** (4 fenêtres × 1.5M) depuis le dashboard
4. **Critère de robustesse** : PF > 1.0 dans ≥ 75% des fenêtres ET `std_pf < 0.30`
5. **Merger uniquement si** OOS cohérent — un PF élevé in-sample avec variance inter-fenêtres élevée = curve-fitting, rejeter

### Règles absolues

- **Jamais de merge sur un résultat in-sample seul**, même si le PF est très bon (ex. PF 1.5 sur 6M peut être PF 0.8 en OOS)
- **Max 3 paramètres optimisés à la fois** — optimiser plus simultanément garantit le surapprentissage
- **Win rate in-sample > 58% sur 6M** = signal fort d'overfitting (la stratégie scalpe un régime particulier)
- **Optuna bayésien** (POST /api/optimize/bayesian) : utilise le walk-forward comme objectif → les paramètres trouvés sont validés OOS par construction
- **Après chaque changement de filtres ou features ML** : reset les poids ML (`reset=True`) et relancer pretrain

### Métriques cibles validées

| Métrique | Seuil acceptable | Seuil optimal |
|---------|-----------------|---------------|
| PF walk-forward (moy) | > 1.0 | > 1.15 |
| std_pf inter-fenêtres | < 0.30 | < 0.20 |
| % fenêtres rentables | ≥ 75% | 100% |
| SL direct | < 38% | < 32% |
| WR | 48–56% | 52–55% |

## Secrets — Never Commit

Store only in Railway Variables, or in the VM's untracked `.env` (chmod 600) — never in a committed file:

- `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID`
- `FRED_API_KEY`
- `ADMIN_USERNAME` / `ADMIN_PASSWORD`
- `AUTH_SECRET` (signature des jetons, lue par `auth.py`). Ce fichier listait `JWT_SECRET`, que **aucun code ne lit** : sans `AUTH_SECRET`, un secret aléatoire est tiré à chaque démarrage. Une ligne `ADMIN_PASSWORD=` ou `AUTH_SECRET=` **vide** est pire qu'absente (mot de passe vide accepté, jetons signés avec une clé vide) : `os.environ.get` ne retombe sur le défaut que si la clé manque.
- `TWELVEDATA_API_KEY` (+ `_BACKTEST`, `_BACKTEST_2`), `FINNHUB_API_KEY` — liste complète dans `.env.example`
