"""
pretrain.py
===========
Pré-entraînement des systèmes d'apprentissage sur données historiques.

Rejoue les trades détectés par la stratégie sur une période passée et
alimente les 3 mécanismes d'apprentissage :
  1. Poids patterns  (Laplace smoothing)
  2. ML Gate         (régression logistique online)
  3. Seuils adaptatifs (ATR_MIN, EMA9 M5, EMA M15)

Le bot démarre ainsi avec la connaissance de centaines de trades
au lieu de partir de zéro.

Usage :
    from pretrain import run_pretrain
    result = run_pretrain("2024-01-01", "2024-12-31", symbol="XAUUSD")
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, Optional, Callable, List

import pandas as pd

import strategy
from strategy import (
    add_indicators, evaluate, active_session, compute_bias,
    MAX_TRADE_MINUTES, SL_ATR_MULT, CET,
)
import strategy_ict
import strategy_sweep
from strategy_ict import evaluate_ict
from strategy_sweep import evaluate_sweep
from backtest import load_m5_data, resample, _try_exit
import database as db
import data_provider as _dp
from ml_gate import AdaptiveThresholds
from risk_manager import drawdown_adjusted_risk_pct

# --------------------------------------------------------------------------- #
# État de progression (partagé avec l'API)
# --------------------------------------------------------------------------- #
_progress: Dict[str, Any] = {
    "running":      False,
    "pct":          0,
    "bars_done":    0,
    "bars_total":   0,
    "trades":       0,
    "wins":         0,
    "status":       "idle",    # idle | running | done | error
    "last_result":  None,
    "strategy_mode": None,
    "error":        None,
}
# Derniers résultats complétés par stratégie (persistent entre les lancements)
_last_by_strategy: Dict[str, Any] = {"A": None, "B": None}
_lock = threading.Lock()

# Sérialise tout run touchant aux attributs globaux de `strategy` (override/restore) —
# walk-forward, Optuna et pretrain simple peuvent tourner dans des threads différents
# et mutent tous le même module partagé. Sans ce verrou leurs runs peuvent interleaver
# et corrompre silencieusement les résultats des deux côtés (voir run_pretrain).
_STRATEGY_OVERRIDE_LOCK = threading.Lock()


def get_progress() -> Dict[str, Any]:
    with _lock:
        return dict(_progress)


def get_last_results() -> Dict[str, Any]:
    with _lock:
        return dict(_last_by_strategy)


def _set(**kwargs):
    with _lock:
        _progress.update(kwargs)


# --------------------------------------------------------------------------- #
# Moteur de pré-entraînement
# --------------------------------------------------------------------------- #
MIN_LOT  = 0.01
LOT_STEP = 0.01


def _size_lots(capital: float, risk_pct: float, sl_distance: float,
               contract_size: float) -> float:
    """Même formule que le live : risk_amount / (sl_distance × contract_size)."""
    if sl_distance <= 0 or contract_size <= 0:
        return MIN_LOT
    risk_amount = capital * (risk_pct / 100.0)
    raw = risk_amount / (sl_distance * contract_size)
    steps = round(raw / LOT_STEP)
    return max(MIN_LOT, round(steps * LOT_STEP, 2))


# Jeux de timeframes. "M5" reproduit exactement le comportement historique ; "H1"
# décale toute la stratégie d'un cran, sans en changer la logique.
#
# Motivation : le coût d'un trade est fixe (~0.30 $ aller-retour sur l'or) alors que
# la cible croît en racine du temps. Sur M5 la friction représente ~4 % du R, sur H1
# ~1 %. Mais il y a 12 fois moins de trades — le passage n'est donc gagnant que si le
# signal est intrinsèquement meilleur, ce que seul ce test peut dire.
#
# `base` est demandé NATIVEMENT au fournisseur (voir load_m5_data(interval=...)) :
# l'historique M5 de Twelve Data s'arrête vers 2022, alors qu'en horaire on remonte
# bien plus loin — ce qui conditionne la possibilité même d'un walk-forward H1.
# `scale` multiplie les constantes exprimées en minutes (timeout, early exit) et,
# en racine, celles exprimées en prix (ATR), l'amplitude croissant en √T.
TIMEFRAME_SETS = {
    "M5": {"base": "5min", "mid": "15min", "high": "60min", "top": "240min", "scale": 1},
    "H1": {"base": "1h",   "mid": "240min", "high": "1440min", "top": "10080min", "scale": 12},
}


def run_pretrain(
    start: str,
    end: str,
    symbol: str = "XAUUSD",
    atr_min: Optional[float] = None,
    reset: bool = True,
    capital: float = 10_000.0,
    risk_pct: float = 5.0,
    strategy_mode: str = "A",
    extra_overrides: Optional[Dict[str, Any]] = None,
    write_to_db: bool = True,
    timeframe_set: str = "M5",              # "M5" (défaut, inchangé) | "H1" (sonde)
    _raw_data: Optional[tuple] = None,      # (df, source) déjà chargé — évite un refetch (voir walk-forward)
) -> Dict[str, Any]:
    """
    Lance le pré-entraînement en mode bloquant.
    Appelé depuis un thread via launch_pretrain().

    capital / risk_pct : reproduisent le sizing du live (plus de lot 0.01 fixe).
    reset=True  : repart de zéro (recommandé la 1ère fois)
    reset=False : accumule sur l'historique existant
    """
    # `write_to_db=False` signale un run isolé (fenêtre walk-forward, essai Optuna) —
    # sans cette garde, chaque fenêtre écrasait le résultat affiché dans le panneau
    # "Pré-entraînement" avec ses propres dates/chiffres, remplacé au fil des fenêtres
    # jusqu'à ne laisser que celui de la dernière — aucun rapport avec un vrai pretrain
    # lancé sur la période sélectionnée dans le panneau.
    if write_to_db:
        _set(running=True, pct=0, bars_done=0, trades=0, wins=0,
             status="running", error=None, last_result=None, strategy_mode=strategy_mode)

    contract_size = 100.0   if symbol == "XAUUSD" else 100000.0
    pip_size      = 0.1     if symbol == "XAUUSD" else 0.0001
    # effective_atr est calculé plus bas, APRÈS l'application des overrides : evaluate()
    # reçoit atr_min en argument explicite, donc un setattr(strategy, "ATR_MIN", ...) ne
    # l'atteint pas (le défaut `atr_min: float = ATR_MIN` est figé à l'import). Le calculer
    # ici, avant les overrides, rendait le champ "ATR minimum" du panel walk-forward
    # silencieusement inopérant.
    if symbol == "XAUUSD":
        spread   = 2.0  * pip_size   # 2.0 pips XAU/USD = 0.20 (réaliste)
        slippage = 0.5  * pip_size   # 0.5 pips XAU/USD = 0.05
    else:
        spread   = 0.2  * pip_size   # 0.2 pips EUR/USD = 0.00002 (identique broker live)
        slippage = 0.05 * pip_size   # 0.05 pips EUR/USD = 0.000005

    # `strategy` est un module global mutable partagé par TOUS les runs (walk-forward,
    # Optuna, pretrain simple). Sans ce verrou, deux runs concurrents (ex: Optuna en
    # cours + walk-forward lancé depuis le panel) peuvent interleaver leurs setattr /
    # restore sur les mêmes attributs et corrompre silencieusement les résultats des
    # deux côtés (constaté : un walk-forward lancé pendant un Optuna en cours a vu
    # son nombre de trades s'effondrer sur une fenêtre sans raison liée aux données).
    _STRATEGY_OVERRIDE_LOCK.acquire()
    # Horodate la fenêtre pour l'audit rétroactif (voir main.py::trading_tick et
    # database.py::find_trades_in_override_windows) — ne doit jamais faire planter le
    # run lui-même si la DB est momentanément indisponible.
    try:
        _override_window_id = db.log_override_window_start(symbol)
    except Exception:
        _override_window_id = None
    _saved_strategy: Dict[str, Any] = {}
    _saved_ict: Dict[str, Any] = {}
    _saved_sweep: Dict[str, Any] = {}
    try:
        # Pendant le pretrain : désactiver BOOTSTRAP_MODE ET restaurer les seuils réels.
        # Sans ça, tous les filtres sont à 0 (valeurs bootstrap) → 5000+ trades bruités
        # → ML Gate apprend du bruit au lieu de vrais signaux de qualité (~200-300 trades).
        _PRETRAIN_OVERRIDES = {
            "BOOTSTRAP_MODE":        False,
            # ATR_MIN volontairement absent : il suit désormais le réglage live
            # (strategy.ATR_MIN, 3.0) via default_atr plus bas. Il valait 2.5 ici, mais
            # cette valeur n'a jamais été appliquée — evaluate() recevait le 3.0 codé en
            # dur. La retirer garde donc le comportement historique inchangé, et évite de
            # réintroduire un écart caché entre le walk-forward et le live.
            "ADX_MIN":               20.0,
            "RSI_M5_LONG_MIN":       45.0,
            "RSI_M5_SHORT_MAX":      55.0,
            "PATTERN_FLOOR":         0.67,
            "MIN_WEIGHT_SUM_LONG":   1.0,
            "ATR_REGIME_MIN_RATIO":  0.65,
            "TREND_BIAS_DISTANCE":   0.5,
            "M15_FILTER_ENABLED":    True,
            "EMA9_FILTER_ENABLED":   True,
            "VWAP_FILTER_ENABLED":   True,
            "BAD_HOURS_CET":         {8, 10, 14},
        }
        if extra_overrides:
            _PRETRAIN_OVERRIDES.update(extra_overrides)
        # Certains overrides ne concernent qu'un seul module (ex: OB_REQUIRE_BOS n'existe
        # que sur strategy_ict, pas strategy) — appliqués/sauvegardés uniquement là où
        # l'attribut existe réellement.
        _saved_strategy = {k: getattr(strategy, k) for k in _PRETRAIN_OVERRIDES if hasattr(strategy, k)}
        _saved_ict = {k: getattr(strategy_ict, k) for k in _PRETRAIN_OVERRIDES if hasattr(strategy_ict, k)}
        # Réglages de la stratégie C (strategy_sweep) : ils n'étaient appliqués
        # nulle part, donc un walk-forward « TP1_MARGIN_ATR=0.5 » mesurait en
        # réalité la valeur d'origine. Seulement les clés passées par l'appelant,
        # pour ne pas toucher la C avec les réglages de la A ci-dessus.
        _saved_sweep = {k: getattr(strategy_sweep, k) for k in (extra_overrides or {})
                        if hasattr(strategy_sweep, k)}
        for k in _saved_sweep:
            setattr(strategy_sweep, k, extra_overrides[k])
        for k, v in _PRETRAIN_OVERRIDES.items():
            if k in _saved_strategy:
                setattr(strategy, k, v)
            if k in _saved_ict:
                setattr(strategy_ict, k, v)

        _tf = TIMEFRAME_SETS.get(timeframe_set, TIMEFRAME_SETS["M5"])
        _scale = _tf["scale"]
        _bar_minutes = 5 * _scale
        if _scale != 1:
            # Les constantes exprimées en MINUTES suivent l'horloge linéairement : un
            # timeout de 75 min sur M5 vaut 15 bougies ; il en faut autant en H1.
            # Celles exprimées en PRIX (ATR) suivent la racine — l'amplitude d'une
            # bougie croît en √T sur une marche aléatoire. Sans ça, un plancher d'ATR
            # calibré pour du M5 laisserait tout passer en H1, et le timeout couperait
            # chaque trade au bout d'une bougie et demie.
            for _k in ("MAX_TRADE_MINUTES", "EARLY_EXIT_MINUTES"):
                # Enregistrées dans _saved_strategy pour que le `finally` commun les
                # restaure : sans ça, un run H1 laisserait un timeout de 900 min au
                # module strategy, et le live suivant en hériterait.
                _saved_strategy.setdefault(_k, getattr(strategy, _k))
            strategy.MAX_TRADE_MINUTES  = int(strategy.MAX_TRADE_MINUTES * _scale)
            strategy.EARLY_EXIT_MINUTES = strategy.EARLY_EXIT_MINUTES * _scale

        # Résolu ici pour que les overrides (walk-forward, Optuna) soient pris en compte :
        # strategy.ATR_MIN vient d'être écrasé si l'appelant l'a demandé.
        default_atr   = strategy.ATR_MIN if symbol == "XAUUSD" else strategy.EURUSD_ATR_MIN
        effective_atr = atr_min if atr_min is not None else default_atr
        if _scale != 1 and atr_min is None:
            effective_atr = round(effective_atr * (_scale ** 0.5), 3)

        # ---- Charger et préparer les données ----
        if write_to_db:
            _set(status="Chargement des données…")
        if _raw_data is not None:
            m5_raw, _preloaded_source = _raw_data
        else:
            m5_raw = load_m5_data(start, end, symbol=symbol, interval=_tf["base"])
            _preloaded_source = None
        if len(m5_raw) < 300:
            raise ValueError("Pas assez de données pour la période sélectionnée.")

        data_start_actual = m5_raw.index[0].isoformat()[:10]
        data_end_actual   = m5_raw.index[-1].isoformat()[:10]
        data_bars_total   = len(m5_raw)
        data_provider_used = _preloaded_source or m5_raw.attrs.get("provider", "unknown")
        try:
            data_end_gap_days = (pd.Timestamp(end) - pd.Timestamp(data_end_actual)).days
        except Exception:
            data_end_gap_days = 0
        data_provider_errors = _dp.get_last_errors()

        m5       = add_indicators(m5_raw)
        m15_full = add_indicators(resample(m5_raw, _tf["mid"]))
        h1_full  = add_indicators(resample(m5_raw, _tf["high"]))
        h4_full  = add_indicators(resample(m5_raw, _tf["top"]))
        # Journalier, pour le mode C uniquement. Calculé UNE fois : le
        # resampler à chaque bougie rendrait la boucle quadratique — sur deux
        # ans de M5 c'est la différence entre une minute et plusieurs heures.
        d1_full  = resample(m5_raw, "1D")
        # ---- Initialiser les systèmes d'apprentissage ----
        # Les instances pretrain ne sauvegardent JAMAIS en DB (isolation totale)
        # pour éviter que l'entraînement sur données historiques écrase ce que
        # le live a appris des vrais trades paper.
        _noop_save = lambda: None

        if reset:
            adaptive = AdaptiveThresholds.__new__(AdaptiveThresholds)
            adaptive.symbol          = symbol
            adaptive.atr_min_default = effective_atr
            adaptive.atr_min   = effective_atr
            adaptive.ema9_mult = 0.5
            adaptive.m15_mult  = 0.3
            adaptive.n_wins    = 0
            adaptive.n_losses  = 0
            adaptive.n_total   = 0
        else:
            adaptive = AdaptiveThresholds(atr_min_default=effective_atr, symbol=symbol)

        # Isolation : les updates restent en mémoire, jamais persistés en DB
        adaptive._save = _noop_save

        # ---- Boucle bar par bar ----
        warmup     = 210
        total      = len(m5) - warmup
        open_trade   = None
        n_trades     = 0
        n_wins       = 0
        equity       = float(capital)
        equity_peak  = float(capital)   # plus haut d'equity — sizing dynamique en drawdown
        equity_curve = [{"ts": m5.index[warmup].isoformat(), "equity": equity}]
        n_false_stops        = 0   # SL direct → prix aurait atteint TP1 dans les 10 bougies suivantes
        n_sl_for_false_check = 0   # total SL directs analysés
        n_false_bes          = 0   # sl_after_tp1 → prix aurait atteint TP2 dans les 20 bougies suivantes
        n_be_for_false_check = 0   # total sl_after_tp1 analysés
        n_false_early_exits         = 0   # early_exit → prix aurait quand même atteint TP1 dans les 12 bougies suivantes
        n_early_exit_for_false_check = 0  # total early_exit analysés
        pnl_wins   = []   # PnL $ des trades gagnants
        pnl_losses = []   # PnL $ (abs) des trades perdants
        mae_wins   = []   # MAE en R des trades gagnants
        mfe_wins   = []   # MFE en R des trades gagnants
        mae_loss   = []   # MAE en R des trades perdants
        mfe_loss   = []   # MFE en R des trades perdants
        trades_log = []   # log détaillé par trade (pour analyse erreur/erreur)
        last_ob_ts = None  # verrou strat B : un seul trade par OB
        rejection_counts: Dict[str, int] = {}  # compter les rejets par étape pipeline
        # Limite journalière (prétrain : 10 trades/jour max)
        max_trades_day = 10
        _day_trades: Dict[str, int] = {}  # date_str → nb trades ce jour

        if write_to_db:
            _set(bars_total=total, status="Analyse des trades historiques…")

        for i in range(warmup, len(m5)):
            ts  = m5.index[i]
            bar = m5.iloc[i]

            # Progression
            done = i - warmup
            if write_to_db and done % 200 == 0:
                _set(pct=round(done / total * 100), bars_done=done,
                     trades=n_trades, wins=n_wins)

            # ---- Gérer le trade ouvert ----
            if open_trade is not None:
                exit_info = _try_exit(open_trade, bar, ts, slippage, contract_size)
                if exit_info is not None:
                    pnl, exit_price, exit_reason = exit_info
                    won = pnl > 0
                    n_trades += 1
                    equity += pnl
                    equity_peak = max(equity_peak, equity)
                    equity_curve.append({"ts": ts.isoformat(), "equity": round(equity, 2)})
                    if won:
                        n_wins += 1
                        pnl_wins.append(pnl)
                    else:
                        pnl_losses.append(abs(pnl))

                    # Collecter MAE/MFE en multiples de R
                    risk = open_trade.get("risk", 0.0)
                    mae_r = round(open_trade.get("mae", 0.0) / risk, 3) if risk > 0 else 0.0
                    mfe_r = round(open_trade.get("mfe", 0.0) / risk, 3) if risk > 0 else 0.0
                    if risk > 0:
                        if won:
                            mae_wins.append(mae_r)
                            mfe_wins.append(mfe_r)
                        else:
                            mae_loss.append(mae_r)
                            mfe_loss.append(mfe_r)

                    features = open_trade.get("ml_features")
                    if features:
                        adaptive.update(features, open_trade["entry"], won)

                    # ---- Analyse false stop ----
                    # Sur un SL direct : est-ce que le prix aurait atteint TP1
                    # dans les 10 bougies suivantes (50 min) ?
                    false_stop = False
                    false_stop_spike_atr = None
                    if exit_reason == "sl":
                        n_sl_for_false_check += 1
                        tp1_level  = open_trade["tp1"]
                        direction  = open_trade["direction"]
                        future     = m5.iloc[i + 1 : i + 11]
                        if direction == "long":
                            false_stop = bool((future["high"] >= tp1_level).any())
                        else:
                            false_stop = bool((future["low"] <= tp1_level).any())
                        if false_stop:
                            n_false_stops += 1
                        # Profondeur du spike : de combien (en ATR) le prix est-il
                        # allé au-delà du SL avant de revenir ?
                        _atr_snap = float(open_trade["ind_snap"].get("atr", 1.0) or 1.0)
                        _sl_lv = float(open_trade["stop_loss"])
                        _near = m5.iloc[i : i + 4]
                        if len(_near) > 0:
                            if direction == "long":
                                false_stop_spike_atr = round(
                                    max(0.0, (_sl_lv - float(_near["low"].min())) / _atr_snap), 3)
                            else:
                                false_stop_spike_atr = round(
                                    max(0.0, (float(_near["high"].max()) - _sl_lv) / _atr_snap), 3)
                        else:
                            false_stop_spike_atr = 0.0

                    # ---- Analyse false breakeven ----
                    # Sur un sl_after_tp1 : est-ce que le prix aurait atteint TP2
                    # dans les 20 bougies suivantes (100 min) ?
                    false_be = False
                    if exit_reason == "sl_after_tp1":
                        n_be_for_false_check += 1
                        tp2_level = open_trade["tp2"]
                        direction = open_trade["direction"]
                        future_be = m5.iloc[i + 1 : i + 21]
                        if direction == "long":
                            false_be = bool((future_be["high"] >= tp2_level).any())
                        else:
                            false_be = bool((future_be["low"] <= tp2_level).any())
                        if false_be:
                            n_false_bes += 1

                    # ---- Analyse false early exit ----
                    # Sur un early_exit (sorti à 15 min faute de conviction) : est-ce que
                    # le prix aurait quand même atteint TP1 dans les 12 bougies suivantes
                    # (60 min — le temps qu'il restait avant MAX_TRADE_MINUTES) ?
                    false_early_exit = False
                    if exit_reason == "early_exit":
                        n_early_exit_for_false_check += 1
                        tp1_level = open_trade["tp1"]
                        direction = open_trade["direction"]
                        future_ee = m5.iloc[i + 1 : i + 13]
                        if direction == "long":
                            false_early_exit = bool((future_ee["high"] >= tp1_level).any())
                        else:
                            false_early_exit = bool((future_ee["low"] <= tp1_level).any())
                        if false_early_exit:
                            n_false_early_exits += 1

                    _snap = open_trade.get("ind_snap", {})
                    trades_log.append({
                        "entry_ts":      open_trade["entry_time"].isoformat(),
                        "exit_ts":       ts.isoformat(),
                        "session":       open_trade.get("session", "?"),
                        "direction":     open_trade["direction"],
                        "entry":         round(open_trade["entry"], 3),
                        "exit_price":    round(float(exit_price), 3),
                        "exit_reason":   exit_reason,
                        "pnl":           round(pnl, 2),
                        # Résultat en R (P&L / risque engagé à l'entrée) : seule
                        # unité comparable d'un trade à l'autre quand le capital
                        # et la taille de lot varient. Utilisé par labo_recherche.
                        "r_mult":        round(pnl / max(open_trade["volume"] * open_trade["risk"] * contract_size, 1e-9), 3),
                        "won":           won,
                        "mae_r":         mae_r,
                        "mfe_r":         mfe_r,
                        "false_stop":           false_stop,
                        "false_stop_spike_atr": false_stop_spike_atr,
                        "false_be":             false_be,
                        "false_early_exit":     false_early_exit,
                        "rsi_m5":        _snap.get("rsi_m5", 50),
                        "rsi_m15":       _snap.get("rsi_m15", 50),
                        "adx_h1":        _snap.get("adx_h1", 0),
                        "atr":           _snap.get("atr", 0),
                        "hour_cet":      _snap.get("hour_cet"),
                        "ema9_dist_r":   _snap.get("ema9_dist_r", 0),
                        "ema200_dist_r": _snap.get("ema200_dist_r", 0),
                        "vwap_side":     _snap.get("vwap_side", 0),
                        "h1_rsi":        _snap.get("h1_rsi", 50),
                        "body_ratio":    _snap.get("body_ratio", 0),
                        "h4_bias":       _snap.get("h4_bias", 0),
                        "sl_dist_atr":   _snap.get("sl_dist_atr", 1.4),
                        "close_pct":     _snap.get("close_pct", 0.5),
                        "day_of_week":   _snap.get("day_of_week", 0),
                        "candles_to_exit": max(1, round(
                            (ts - open_trade["entry_time"]).total_seconds() / 300
                        )),
                        # TP1 atteint ou non — l'exit_reason ne suffit pas à le déduire
                        # pour un "timeout", qui survient aussi bien avant qu'après TP1.
                        # Nécessaire pour p(TP2 | TP1), cf. _diag_tp1_to_tp2().
                        "tp1_reached":   bool(open_trade.get("tp1_done")),
                    })

                    open_trade = None

            # ---- Chercher une entrée ----
            if open_trade is not None:
                continue

            # Pré-filtrage session rapide (évite 80 % des appels evaluate) — on
            # tague quand même le rejet, sinon ces bougies (≈2/3 des heures d'une
            # journée) disparaissent silencieusement du diagnostic rejection_counts.
            # Le mode C est volontairement hors de ce pré-filtre : la méthode
            # qu'il transcrit ne dit rien des sessions, et la lui imposer
            # reviendrait à tester « la méthode ET notre horaire » au lieu de
            # la méthode. C'est toute la raison d'être d'un mode séparé.
            sess = active_session(ts.to_pydatetime())
            if strategy_mode != "C" and sess is None:
                rejection_counts["session"] = rejection_counts.get("session", 0) + 1
                continue

            m15_s = m15_full.iloc[:m15_full.index.searchsorted(ts, side="right")]
            h1_s  = h1_full.iloc[:h1_full.index.searchsorted(ts, side="right")]

            # evaluate() / evaluate_ict() SANS ml_gate ni adaptive → signal brut
            h4_s = None
            if strategy_mode == "C":
                d1_s = d1_full.iloc[:d1_full.index.searchsorted(ts, side="right")]
                sig = evaluate_sweep(
                    m5.iloc[max(0, i - 288): i + 1], m15_s, h1_s, d1_s,
                    now=ts.to_pydatetime(), _reject_log=rejection_counts,
                )
            elif strategy_mode == "B":
                ICT_M5_WINDOW = 576
                m5_win = m5.iloc[max(0, i - ICT_M5_WINDOW + 1): i + 1]
                sig = evaluate_ict(m5_win, m15_s, h1_s, now=ts.to_pydatetime(),
                                   atr_min=effective_atr)
                # Verrou : un seul trade par OB (évite entrées multiples sur le même OB)
                if sig is not None:
                    ob_ts = sig.meta.get("ob_ts")
                    if ob_ts is not None and ob_ts == last_ob_ts:
                        sig = None
            else:
                h4_s = h4_full.iloc[:h4_full.index.searchsorted(ts, side="right")]
                sig = evaluate(
                    m5.iloc[:i + 1], m15_s, h1_s, h4=h4_s,
                    now=ts.to_pydatetime(),
                    check_session=True,
                    atr_min=effective_atr,
                    _reject_log=rejection_counts,
                )

            if sig is None:
                continue

            # Limite journalière (même règle que le live)
            day_key = ts.strftime("%Y-%m-%d")
            if _day_trades.get(day_key, 0) >= max_trades_day:
                continue
            _day_trades[day_key] = _day_trades.get(day_key, 0) + 1

            # Verrou strat B : mémoriser l'OB utilisé pour ce trade
            if strategy_mode == "B":
                last_ob_ts = sig.meta.get("ob_ts")

            fill = sig.entry + (spread + slippage) * (1 if sig.direction == "long" else -1)
            # Rejeter si TP1 non rentable après coûts aller+retour (spread + 2×slippage)
            _roundtrip = spread + 2 * slippage
            if sig.direction == "long"  and sig.take_profit1 <= sig.entry + _roundtrip:
                continue
            if sig.direction == "short" and sig.take_profit1 >= sig.entry - _roundtrip:
                continue
            sl_dist = abs(fill - sig.stop_loss)
            effective_risk_pct = drawdown_adjusted_risk_pct(
                risk_pct, equity, equity_peak,
                strategy.DRAWDOWN_SIZING_ENABLED,
                strategy.DRAWDOWN_SIZING_THRESHOLD_PCT,
                strategy.DRAWDOWN_SIZING_FACTOR,
            )
            volume = _size_lots(equity, effective_risk_pct, sl_dist, contract_size)
            h1_cur  = h1_s.iloc[-1]  if len(h1_s)  > 0 else pd.Series(dtype=float)
            m15_cur = m15_s.iloc[-1] if len(m15_s) > 0 else pd.Series(dtype=float)
            open_trade = {
                "direction":    sig.direction,
                "session":      sess,
                "entry_time":   ts.to_pydatetime(),
                "entry":        fill,
                "stop_loss":    sig.stop_loss,
                "tp1":          sig.take_profit1,
                "tp2":          sig.take_profit2,
                "volume":       volume,
                "tp1_done":      False,
                "be_after_tp1":  strategy.BE_AFTER_TP1,
                "tp1_close_all": bool(sig.meta.get("tp1_close_all", False)),
                "bar_minutes":  _bar_minutes,
                "remaining":    volume,
                "realised":     0.0,
                "max_exit_time": ts.to_pydatetime() + timedelta(minutes=sig.max_duration_min),
                "ml_features":  sig.meta.get("ml_features"),
                "risk":         sl_dist,
                "mae":          0.0,
                "mfe":          0.0,
                "ind_snap": {
                    "rsi_m5":       float(bar.get("rsi", 50) or 50),
                    "rsi_m15":      float(m15_cur.get("rsi", 50) or 50),
                    "adx_h1":       float(h1_cur.get("adx", 0) or 0),
                    "atr":          float(bar.get("atr", 0) or 0),
                    "hour_cet":     ts.astimezone(CET).hour,
                    "ema9_dist_r":  round(
                        abs(float(bar.get("close", 0) or 0) - float(bar.get("ema9", 0) or 0))
                        / max(float(bar.get("atr", 1) or 1), 0.001), 2
                    ),
                    "ema200_dist_r": round(
                        (float(h1_cur.get("close", 0) or 0) - float(h1_cur.get("ema200", 0) or 0))
                        / max(float(h1_cur.get("atr", 1) or 1), 0.001), 2
                    ),
                    "vwap_side": 1 if float(bar.get("close", 0) or 0) >= float(bar.get("vwap", bar.get("close", 0)) or 0) else 0,
                    "h1_rsi":    float(h1_cur.get("rsi", 50) or 50),
                    "body_ratio": round(
                        abs(float(bar.get("close", 0) or 0) - float(bar.get("open", 0) or 0))
                        / max(float(bar.get("atr", 1) or 1), 0.001), 2
                    ),
                    "sl_dist_atr": round(
                        sl_dist / max(float(bar.get("atr", 1) or 1), 0.001), 2
                    ),
                    "close_pct": round(
                        (float(bar.get("close", 0) or 0) - float(bar.get("low", 0) or 0))
                        / max(float(bar.get("high", 0) or 0) - float(bar.get("low", 0) or 0), 0.001), 2
                    ),
                    "day_of_week": ts.weekday(),
                    "h4_bias": (
                        1 if compute_bias(h4_s) == "LONG"
                        else -1 if compute_bias(h4_s) == "SHORT"
                        else 0
                    ) if h4_s is not None and len(h4_s) > 0 else 0,
                },
            }

        # ---- WR par session ----
        from collections import defaultdict as _dd
        _by_sess: dict = _dd(lambda: {"n": 0, "wins": 0})
        for _t in trades_log:
            _s = _t.get("session", "")
            if _s:
                _by_sess[_s]["n"] += 1
                _by_sess[_s]["wins"] += int(_t["won"])
        wr_by_session = {
            _s: {"n": _v["n"], "wr": round(_v["wins"] / _v["n"], 3)}
            for _s, _v in _by_sess.items() if _v["n"] >= 3
        }

        # ---- WR par heure CET ----
        _by_hour: dict = _dd(lambda: {"n": 0, "wins": 0})
        for _t in trades_log:
            _h = _t.get("hour_cet")
            if _h is not None:
                _by_hour[_h]["n"]    += 1
                _by_hour[_h]["wins"] += int(_t["won"])
        wr_by_hour = {
            str(_h): {"n": _v["n"], "wr": round(_v["wins"] / _v["n"], 3)}
            for _h, _v in sorted(_by_hour.items()) if _v["n"] >= 3
        }

        # ---- Profondeur des faux stops (spike ATR au-delà du SL) ----
        _spike_list = sorted([
            t["false_stop_spike_atr"]
            for t in trades_log
            if t.get("false_stop") and t.get("false_stop_spike_atr") is not None
        ])
        if _spike_list:
            _n_sp = len(_spike_list)
            def _perc(lst, p):
                return lst[max(0, min(len(lst) - 1, int(len(lst) * p / 100)))]
            false_stop_spike_stats = {
                "n":   _n_sp,
                "avg": round(sum(_spike_list) / _n_sp, 3),
                "p50": round(_perc(_spike_list, 50), 3),
                "p80": round(_perc(_spike_list, 80), 3),
                "p90": round(_perc(_spike_list, 90), 3),
                "coverage": {
                    str(thresh): round(
                        sum(1 for d in _spike_list if d <= thresh) / _n_sp * 100, 1
                    )
                    for thresh in [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
                },
            }
        else:
            false_stop_spike_stats = None

        # ---- % faux stops par heure CET ----
        _fs_by_hour: dict = _dd(lambda: {"n_sl": 0, "n_fs": 0})
        for _t in trades_log:
            if _t.get("exit_reason") == "sl":
                _h = _t.get("hour_cet")
                if _h is not None:
                    _fs_by_hour[_h]["n_sl"] += 1
                    if _t.get("false_stop"):
                        _fs_by_hour[_h]["n_fs"] += 1
        false_stop_by_hour = {
            str(_h): {
                "n_sl":          _v["n_sl"],
                "n_false_stops": _v["n_fs"],
                "pct_false":     round(_v["n_fs"] / _v["n_sl"] * 100, 1) if _v["n_sl"] else 0.0,
            }
            for _h, _v in sorted(_fs_by_hour.items()) if _v["n_sl"] >= 2
        }

        # ---- Diagnostic par jour de semaine ----
        _DOW = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
        _by_dow: dict = _dd(lambda: {"n": 0, "wins": 0, "sl": 0, "fs": 0, "sl_dist": [], "body": []})
        for _t in trades_log:
            _d = _t.get("day_of_week", 0)
            _k = _DOW[_d] if _d < len(_DOW) else str(_d)
            _by_dow[_k]["n"] += 1
            _by_dow[_k]["wins"] += int(_t["won"])
            if _t.get("exit_reason") == "sl":
                _by_dow[_k]["sl"] += 1
                if _t.get("false_stop"):
                    _by_dow[_k]["fs"] += 1
            _by_dow[_k]["sl_dist"].append(_t.get("sl_dist_atr", 1.4))
            _by_dow[_k]["body"].append(_t.get("body_ratio", 0))
        diag_by_dow = {
            _k: {
                "n":           _v["n"],
                "wr":          round(_v["wins"] / _v["n"] * 100, 1) if _v["n"] else 0,
                "sl_pct":      round(_v["sl"] / _v["n"] * 100, 1) if _v["n"] else 0,
                "fs_pct":      round(_v["fs"] / _v["sl"] * 100, 1) if _v["sl"] else 0,
                "sl_dist_atr": round(sum(_v["sl_dist"]) / len(_v["sl_dist"]), 2) if _v["sl_dist"] else 0,
                "body_ratio":  round(sum(_v["body"]) / len(_v["body"]), 2) if _v["body"] else 0,
            }
            for _k, _v in _by_dow.items() if _v["n"] >= 2
        }

        # ---- False stops par distance SL (buckets en ATR) ----
        _fs_by_dist: dict = _dd(lambda: {"n_sl": 0, "n_fs": 0})
        for _t in trades_log:
            if _t.get("exit_reason") == "sl":
                _d = _t.get("sl_dist_atr", 1.4)
                if _d < 0.8:   _bk = "<0.8 ATR (très serré)"
                elif _d < 1.2: _bk = "0.8–1.2 ATR"
                elif _d < 1.6: _bk = "1.2–1.6 ATR"
                else:          _bk = ">1.6 ATR (large)"
                _fs_by_dist[_bk]["n_sl"] += 1
                if _t.get("false_stop"):
                    _fs_by_dist[_bk]["n_fs"] += 1
        false_stop_by_sl_dist = {
            _k: {
                "n_sl":      _v["n_sl"],
                "n_fs":      _v["n_fs"],
                "pct_false": round(_v["n_fs"] / _v["n_sl"] * 100, 1) if _v["n_sl"] else 0.0,
            }
            for _k, _v in _fs_by_dist.items() if _v["n_sl"] >= 1
        }

        # ---- False stops par body_ratio ----
        _fs_by_body: dict = _dd(lambda: {"n_sl": 0, "n_fs": 0})
        for _t in trades_log:
            if _t.get("exit_reason") == "sl":
                _b = _t.get("body_ratio", 0)
                if _b < 0.15:   _bk = "<0.15 (doji)"
                elif _b < 0.30: _bk = "0.15–0.30 (faible)"
                elif _b < 0.50: _bk = "0.30–0.50 (moyen)"
                else:           _bk = ">0.50 (fort)"
                _fs_by_body[_bk]["n_sl"] += 1
                if _t.get("false_stop"):
                    _fs_by_body[_bk]["n_fs"] += 1
        false_stop_by_body = {
            _k: {
                "n_sl":      _v["n_sl"],
                "n_fs":      _v["n_fs"],
                "pct_false": round(_v["n_fs"] / _v["n_sl"] * 100, 1) if _v["n_sl"] else 0.0,
            }
            for _k, _v in _fs_by_body.items() if _v["n_sl"] >= 1
        }

        # ---- Diagnostic LONG vs SHORT ----
        _by_dir: dict = _dd(lambda: {
            "n": 0, "wins": 0, "sl": 0, "fs": 0,
            "sl_dist": [], "close_pct": [], "body": [], "candles": [], "atr": [],
        })
        for _t in trades_log:
            _dir = _t.get("direction", "long")
            _by_dir[_dir]["n"] += 1
            _by_dir[_dir]["wins"] += int(_t["won"])
            if _t.get("exit_reason") == "sl":
                _by_dir[_dir]["sl"] += 1
                if _t.get("false_stop"):
                    _by_dir[_dir]["fs"] += 1
            _by_dir[_dir]["sl_dist"].append(_t.get("sl_dist_atr", 1.4))
            _by_dir[_dir]["close_pct"].append(_t.get("close_pct", 0.5))
            _by_dir[_dir]["body"].append(_t.get("body_ratio", 0))
            _by_dir[_dir]["candles"].append(_t.get("candles_to_exit", 5))
            _by_dir[_dir]["atr"].append(_t.get("atr", 0))
        def _lmean(lst): return round(sum(lst) / len(lst), 2) if lst else 0
        diag_by_direction = {
            _dir: {
                "n":            _v["n"],
                "wr":           round(_v["wins"] / _v["n"] * 100, 1) if _v["n"] else 0,
                "sl_pct":       round(_v["sl"] / _v["n"] * 100, 1) if _v["n"] else 0,
                "fs_pct":       round(_v["fs"] / _v["sl"] * 100, 1) if _v["sl"] else 0,
                "sl_dist_atr":  _lmean(_v["sl_dist"]),
                "close_pct":    _lmean(_v["close_pct"]),
                "body_ratio":   _lmean(_v["body"]),
                "candles_exit": _lmean(_v["candles"]),
                "atr_entry":    _lmean(_v["atr"]),
            }
            for _dir, _v in _by_dir.items() if _v["n"] >= 3
        }

        # ---- Diagnostic LONG/SHORT par alignement H4 (voir _diag_by_direction_regime) ----
        diag_by_direction_regime = _diag_by_direction_regime(trades_log)

        # ---- Diagnostic LONG/SHORT par type de sortie (voir _diag_by_direction_exit_reason) ----
        diag_by_direction_exit_reason = _diag_by_direction_exit_reason(trades_log)

        # ---- Ratio d'efficacité directionnelle (Kaufman) sur H1 ----
        # Contrairement à avg_adx_h1 (moyenné seulement sur les trades pris), ceci
        # mesure le PRIX lui-même sur toute la fenêtre, trades ou pas : 1.0 = aller
        # simple (tendance pure), proche de 0 = aller-retour (range/chop). Sert à
        # distinguer un "mauvais régime" (chop) d'un simple manque de chance sur
        # un petit échantillon de trades.
        _h1_close = h1_full["close"].dropna()
        if len(_h1_close) >= 2:
            _path_len = _h1_close.diff().abs().sum()
            efficiency_ratio_h1 = (
                round(float(abs(_h1_close.iloc[-1] - _h1_close.iloc[0]) / _path_len), 3)
                if _path_len else 0.0
            )
        else:
            efficiency_ratio_h1 = None

        # ---- Signature de régime (tous trades confondus, pas juste SL/TP2) ----
        # Sert à comparer les fenêtres walk-forward entre elles : une fenêtre à
        # PF bas a-t-elle un ADX H1 moyen plus faible, un biais directionnel, etc.
        regime_signature = None
        if trades_log:
            _n = len(trades_log)
            _n_long  = sum(1 for t in trades_log if t.get("direction") == "long")
            _n_short = _n - _n_long
            _wins_long  = sum(1 for t in trades_log if t.get("direction") == "long"  and t["won"])
            _wins_short = sum(1 for t in trades_log if t.get("direction") == "short" and t["won"])
            _avg_atr_raw = sum(t.get("atr", 0) for t in trades_log) / _n
            regime_signature = {
                "avg_adx_h1":  round(sum(t.get("adx_h1", 0) for t in trades_log) / _n, 1),
                # EUR/USD ATR (~0.0003) arrondi à 3 décimales affiche 0.0 — même correctif
                # que l'AtrGauge live (CLAUDE.md), adapté ici sur la magnitude de la valeur.
                "avg_atr":     round(_avg_atr_raw, 5 if abs(_avg_atr_raw) < 1 else 3),
                "avg_rsi_h1":  round(sum(t.get("h1_rsi", 50) for t in trades_log) / _n, 1),
                "pct_long":    round(_n_long / _n * 100, 1),
                "wr_long":     round(_wins_long / _n_long * 100, 1) if _n_long else None,
                "wr_short":    round(_wins_short / _n_short * 100, 1) if _n_short else None,
                "efficiency_ratio_h1": efficiency_ratio_h1,
            }

        # ---- Diagnostic indicateurs par outcome ----
        def _grp_means(log, outcome):
            grp = [t for t in log if t.get("exit_reason") == outcome]
            if not grp:
                return None
            def _mean(key, default=0):
                vals = [t[key] for t in grp if t.get(key) is not None]
                return round(sum(vals) / len(vals), 2) if vals else default
            return {
                "n":             len(grp),
                "rsi_m5":        round(_mean("rsi_m5", 50), 1),
                "rsi_m15":       round(_mean("rsi_m15", 50), 1),
                "adx_h1":        round(_mean("adx_h1", 0), 1),
                "atr":           round(_mean("atr", 0), 2),
                "ema9_dist_r":   round(_mean("ema9_dist_r", 0), 2),
                "ema200_dist_r": round(_mean("ema200_dist_r", 0), 2),
                "vwap_above_pct": round(
                    sum(1 for t in grp if t.get("vwap_side") == 1) / len(grp) * 100, 1
                ),
                "h1_rsi":    round(_mean("h1_rsi", 50), 1),
                "body_ratio": round(_mean("body_ratio", 0), 2),
                "h4_bias":   round(_mean("h4_bias", 0), 2),
                "sl_dist_atr": round(_mean("sl_dist_atr", 1.4), 2),
                "close_pct":  round(_mean("close_pct", 0.5), 2),
                "candles_to_exit": round(_mean("candles_to_exit", 5), 1),
                "london_pct": round(
                    sum(1 for t in grp if t.get("session") == "London") / len(grp) * 100, 1
                ),
            }

        _diag_outcomes = [("sl", "SL_direct"), ("tp2", "TP2"),
                          ("sl_after_tp1", "SL_TP1"), ("timeout", "Timeout")]
        indicator_diagnostic = {
            label: _grp_means(trades_log, key)
            for key, label in _diag_outcomes
            if _grp_means(trades_log, key) is not None
        }

        _sl  = indicator_diagnostic.get("SL_direct", {})
        _tp2 = indicator_diagnostic.get("TP2", {})
        print("\n=== DIAGNOSTIC INDICATEURS PAR OUTCOME ===")
        print(f"{'Indicateur':<14}{'SL_direct':>10}{'TP2':>10}{'Δ(SL-TP2)':>12}")
        print("-" * 46)
        for _k, _lbl in [("rsi_m5","RSI M5"), ("rsi_m15","RSI M15"),
                          ("adx_h1","ADX H1"), ("atr","ATR"),
                          ("h1_rsi","RSI H1"), ("body_ratio","Corps/ATR"),
                          ("london_pct","London%")]:
            _sv = _sl.get(_k, "?")
            _tv = _tp2.get(_k, "?")
            _delta = f"{_sv - _tv:+.1f}" if isinstance(_sv, float) and isinstance(_tv, float) else ""
            print(f"{_lbl:<14}{str(_sv):>10}{str(_tv):>10}{_delta:>12}")
        print(f"  N: SL_direct={_sl.get('n','?')}, TP2={_tp2.get('n','?')}, "
              f"SL_TP1={indicator_diagnostic.get('SL_TP1',{}).get('n','?')}")
        print("==========================================\n")

        # ---- Persister les seuils adaptatifs (sauf en mode walk-forward) ----
        if write_to_db:
            db.save_adaptive_thresholds(symbol, {
                "atr_min":   adaptive.atr_min,
                "ema9_mult": adaptive.ema9_mult,
                "m15_mult":  adaptive.m15_mult,
                "n_wins":    adaptive.n_wins,
                "n_losses":  adaptive.n_losses,
                "n_total":   adaptive.n_total,
            })

        win_rate = round(n_wins / n_trades, 3) if n_trades else 0.0

        import statistics as _stats
        def _avg(lst): return round(_stats.mean(lst), 3) if lst else 0.0

        gross_profit = round(sum(pnl_wins),   2)
        gross_loss   = round(sum(pnl_losses), 2)
        net_pnl      = round(gross_profit - gross_loss, 2)
        profit_factor = round(gross_profit / gross_loss, 3) if gross_loss else 0.0
        avg_win  = round(_stats.mean(pnl_wins),   2) if pnl_wins   else 0.0
        avg_loss = round(_stats.mean(pnl_losses), 2) if pnl_losses else 0.0

        result = {
            "n_trades":      n_trades,
            "n_wins":        n_wins,
            "win_rate":      win_rate,
            "gross_profit":  gross_profit,
            "gross_loss":    gross_loss,
            "net_pnl":       net_pnl,
            "profit_factor": profit_factor,
            "avg_win":       avg_win,
            "avg_loss":      avg_loss,
            "period":        f"{start} → {end}",
            "data_coverage": {
                "requested_start": start,
                "requested_end":   end,
                "actual_start":    data_start_actual,
                "actual_end":      data_end_actual,
                "bars":            data_bars_total,
                "provider":        data_provider_used,
                "end_gap_days":    data_end_gap_days,
                # Couvre le début ET la fin de la période demandée (tolérance 3j pour
                # week-ends / dernier jour non encore clôturé côté provider).
                "full_coverage":   data_start_actual <= start and data_end_gap_days <= 3,
                "provider_errors": data_provider_errors or None,
            },
            "symbol":        symbol,
            "atr_min_final": round(adaptive.atr_min, 4),
            "ema9_mult_final": round(adaptive.ema9_mult, 3),
            "m15_mult_final":  round(adaptive.m15_mult, 3),
            "ml_samples":    0,
            "equity_curve":  equity_curve,
            "trades_log":    trades_log,
            "excursion": {
                "avg_mae_r_wins": _avg(mae_wins),
                "avg_mfe_r_wins": _avg(mfe_wins),
                "avg_mae_r_loss": _avg(mae_loss),
                "avg_mfe_r_loss": _avg(mfe_loss),
                # % pertes qui avaient atteint 0.5R favorable → "near-wins"
                "pct_loss_mfe_gt_half_r": round(
                    sum(1 for v in mfe_loss if v >= 0.5) / len(mfe_loss) * 100, 1
                ) if mfe_loss else 0.0,
                # % gains qui ont subi >0.5R adverse → entrée trop tôt
                "pct_win_mae_gt_half_r": round(
                    sum(1 for v in mae_wins if v >= 0.5) / len(mae_wins) * 100, 1
                ) if mae_wins else 0.0,
            },
            "false_stops": {
                "n_sl_direct":   n_sl_for_false_check,
                "n_false_stops": n_false_stops,
                "pct_false_stops": round(
                    n_false_stops / n_sl_for_false_check * 100, 1
                ) if n_sl_for_false_check else 0.0,
            },
            "false_breakevens": {
                "n_sl_after_tp1": n_be_for_false_check,
                "n_false_bes":    n_false_bes,
                # % de sl_after_tp1 où le prix aurait atteint TP2 dans les 20 bougies suivantes
                "pct_false_bes": round(
                    n_false_bes / n_be_for_false_check * 100, 1
                ) if n_be_for_false_check else 0.0,
            },
            "false_early_exits": {
                "n_early_exit":          n_early_exit_for_false_check,
                "n_false_early_exits":   n_false_early_exits,
                # % d'early_exit où le prix aurait quand même atteint TP1 dans les 12 bougies suivantes
                "pct_false_early_exits": round(
                    n_false_early_exits / n_early_exit_for_false_check * 100, 1
                ) if n_early_exit_for_false_check else 0.0,
            },
            "indicator_diagnostic":   indicator_diagnostic,
            "wr_by_session":          wr_by_session,
            "wr_by_hour":             wr_by_hour,
            "false_stop_spike_stats": false_stop_spike_stats,
            "false_stop_by_hour":     false_stop_by_hour,
            "false_stop_by_sl_dist":  false_stop_by_sl_dist,
            "false_stop_by_body":     false_stop_by_body,
            "diag_by_dow":            diag_by_dow,
            "diag_by_direction":      diag_by_direction,
            "diag_by_direction_regime": diag_by_direction_regime,
            "diag_by_direction_exit_reason": diag_by_direction_exit_reason,
            "diag_tp1_to_tp2":        _diag_tp1_to_tp2(trades_log),
            "diag_mfe_distribution":  _diag_mfe_distribution(trades_log),
            "diag_mae_distribution":  _diag_mae_distribution(trades_log),
            "regime_signature":       regime_signature,
            "efficiency_ratio_h1":    efficiency_ratio_h1,
            "rejection_counts":       dict(sorted(rejection_counts.items(), key=lambda x: -x[1])),
            "sl_atr_mult":            SL_ATR_MULT,
        }
        if write_to_db:
            with _lock:
                _last_by_strategy[strategy_mode] = result
            _set(running=False, pct=100, bars_done=total, trades=n_trades,
                 wins=n_wins, status="done", last_result=result)
        return result

    except Exception as exc:
        if write_to_db:
            _set(running=False, status="error", error=str(exc))
        raise

    finally:
        try:
            for k, v in _saved_strategy.items():
                setattr(strategy, k, v)
            for k, v in _saved_ict.items():
                setattr(strategy_ict, k, v)
            for k, v in _saved_sweep.items():
                setattr(strategy_sweep, k, v)
        finally:
            try:
                if _override_window_id is not None:
                    db.log_override_window_end(_override_window_id)
            except Exception:
                pass
            _STRATEGY_OVERRIDE_LOCK.release()


# --------------------------------------------------------------------------- #
# Lancement asynchrone (appelé depuis l'API)
# --------------------------------------------------------------------------- #
def launch_pretrain(
    start: str,
    end: str,
    symbol: str = "XAUUSD",
    atr_min: Optional[float] = None,
    reset: bool = True,
    capital: float = 10_000.0,
    risk_pct: float = 5.0,
    strategy_mode: str = "A",
    on_complete=None,
    extra_overrides: Optional[Dict[str, Any]] = None,
) -> None:
    """Lance le pré-entraînement dans un thread daemon (non-bloquant)."""
    if get_progress()["running"]:
        return

    # Pre-set running=True before the thread starts so the API response is
    # consistent even if the thread hasn't had a chance to run yet.
    _set(running=True, pct=0, bars_done=0, bars_total=0, trades=0, wins=0,
         status="Démarrage…", error=None, last_result=None)

    def _run():
        try:
            run_pretrain(start, end, symbol=symbol, atr_min=atr_min, reset=reset,
                         capital=capital, risk_pct=risk_pct, strategy_mode=strategy_mode,
                         extra_overrides=extra_overrides)
            if on_complete:
                on_complete()
        except Exception as exc:
            _set(running=False, status="error", error=str(exc))

    threading.Thread(target=_run, daemon=True, name="pretrain").start()


# --------------------------------------------------------------------------- #
# Comparaison fenêtres gagnantes vs perdantes — quels facteurs de régime
# (ADX, ATR, %LONG, SL_direct%, blocages pipeline...) diffèrent le plus entre
# les deux groupes, calculé sur les vraies données de chaque run.
# --------------------------------------------------------------------------- #
def _compare_window_regimes(windows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    valid = [w for w in windows if w.get("n_trades", 0) >= 5 and w.get("regime_signature")]
    if len(valid) < 4:
        return None

    profitable = [w for w in valid if w["profit_factor"] > 1.0]
    losing = [w for w in valid if w["profit_factor"] <= 1.0]
    if not profitable or not losing:
        return None

    def _avg(group, extractor):
        vals = [v for w in group if (v := extractor(w)) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    numeric_fields = [
        ("ADX H1 moyen",          lambda w: w["regime_signature"].get("avg_adx_h1")),
        ("ATR moyen",             lambda w: w["regime_signature"].get("avg_atr")),
        ("RSI H1 moyen",          lambda w: w["regime_signature"].get("avg_rsi_h1")),
        ("% trades LONG",         lambda w: w["regime_signature"].get("pct_long")),
        ("Efficacité H1 (trend)", lambda w: w["regime_signature"].get("efficiency_ratio_h1")),
        ("SL direct %",           lambda w: w.get("sl_direct_pct")),
        # win_rate est stocké en ratio (0-1, ex. 0.619) partout ailleurs dans pretrain.py —
        # ×100 ici pour rester sur la même échelle "%" que les autres facteurs affichés.
        ("Win rate %",            lambda w: w["win_rate"] * 100 if w.get("win_rate") is not None else None),
    ]

    comparisons = []
    for label, extractor in numeric_fields:
        avg_win = _avg(profitable, extractor)
        avg_lose = _avg(losing, extractor)
        if avg_win is None or avg_lose is None:
            continue
        comparisons.append({
            "factor": label,
            "avg_fenetres_gagnantes": avg_win,
            "avg_fenetres_perdantes": avg_lose,
            "diff": round(avg_win - avg_lose, 3),
        })

    # Blocages pipeline — proportion normalisée par fenêtre (pas les comptes bruts,
    # qui dépendent du nombre de bougies chargées, très variable selon la période).
    def _rejection_pct(w, stage):
        rc = w.get("rejection_counts") or {}
        total = sum(rc.values())
        return (rc.get(stage, 0) / total * 100) if total else None

    all_stages = set()
    for w in valid:
        all_stages.update((w.get("rejection_counts") or {}).keys())

    for stage in sorted(all_stages):
        avg_win = _avg(profitable, lambda w, s=stage: _rejection_pct(w, s))
        avg_lose = _avg(losing, lambda w, s=stage: _rejection_pct(w, s))
        if avg_win is None or avg_lose is None:
            continue
        comparisons.append({
            "factor": f"Blocage pipeline : {stage}",
            "avg_fenetres_gagnantes": round(avg_win, 1),
            "avg_fenetres_perdantes": round(avg_lose, 1),
            "diff": round(avg_win - avg_lose, 1),
        })

    comparisons.sort(key=lambda c: abs(c["diff"]), reverse=True)

    return {
        "n_fenetres_gagnantes": len(profitable),
        "n_fenetres_perdantes": len(losing),
        "facteurs": comparisons,
    }


def _diag_by_direction_regime(trades_log: List[Dict[str, Any]]) -> Dict[str, Any]:
    """LONG/SHORT segmentés par alignement H4 (h4_bias déjà capturé par trade dans
    ind_snap au moment de l'ouverture — voir run_pretrain()). Teste si la faiblesse
    du LONG (diag_by_direction) tient au régime du moment (H1 dit LONG mais H4 ne
    confirme pas — juste un rebond dans une tendance H4 plus large toujours
    baissière) ou persiste même quand H4 confirme un vrai régime haussier soutenu.
    Seuil n>=3 par groupe, comme diag_by_direction, pour ignorer les échantillons
    trop bruités pour être interprétables."""
    from collections import defaultdict as _dd

    by_group: dict = _dd(lambda: {"n": 0, "wins": 0, "pnl": 0.0})
    for t in trades_log:
        direction = t.get("direction", "long")
        h4 = t.get("h4_bias", 0)
        aligned = (direction == "long" and h4 == 1) or (direction == "short" and h4 == -1)
        key = f"{direction}_h4_aligné" if aligned else f"{direction}_h4_non_aligné"
        by_group[key]["n"] += 1
        by_group[key]["wins"] += int(t.get("won", False))
        by_group[key]["pnl"] += t.get("pnl", 0.0)

    return {
        key: {
            "n":   v["n"],
            "wr":  round(v["wins"] / v["n"] * 100, 1) if v["n"] else 0,
            "pnl": round(v["pnl"], 2),
        }
        for key, v in by_group.items() if v["n"] >= 3
    }


def _diag_by_direction_exit_reason(trades_log: List[Dict[str, Any]]) -> Dict[str, Any]:
    """LONG/SHORT segmentés par type de sortie (tp1/tp2/sl/sl_after_tp1/timeout/
    early_exit). diag_by_direction_regime montre un WR quasi identique LONG vs SHORT
    "H4 aligné" (54.6% vs 54.0%) mais un PnL de signe opposé — donc l'écart n'est pas
    un problème de régime/alignement, plutôt une différence dans COMMENT chaque
    direction gagne/perd (plus de SL direct, moins de TP2 atteint, etc.). Ce
    diagnostic isole quelle catégorie de sortie porte l'écart. Seuil n>=3 par groupe,
    comme les autres diagnostics par direction."""
    from collections import defaultdict as _dd

    _known = {"tp1", "tp2", "sl", "sl_after_tp1", "timeout", "early_exit"}
    by_group: dict = _dd(lambda: {"n": 0, "wins": 0, "pnl": 0.0})
    by_dir_total: dict = _dd(int)
    for t in trades_log:
        direction = t.get("direction", "long")
        by_dir_total[direction] += 1
        reason = t.get("exit_reason") or "other"
        bucket = reason if reason in _known else "other"
        key = f"{direction}_{bucket}"
        by_group[key]["n"] += 1
        by_group[key]["wins"] += int(t.get("won", False))
        by_group[key]["pnl"] += t.get("pnl", 0.0)

    return {
        key: {
            "n":       v["n"],
            "pct":     round(v["n"] / by_dir_total[key.split("_", 1)[0]] * 100, 1),
            "avg_pnl": round(v["pnl"] / v["n"], 2) if v["n"] else 0,
            "pnl":     round(v["pnl"], 2),
        }
        for key, v in by_group.items() if v["n"] >= 3
    }


def diag_real_trades_by_day_volatility(symbol: str = "XAUUSD", _trades: Optional[List[Dict[str, Any]]] = None,
                                        _m5: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Diagnostic sur les VRAIS trades déjà exécutés (pas une simulation pretrain) :
    regroupe l'historique réel par jour calendaire CET et calcule, pour chaque jour,
    le % de sorties "early_exit" et l'ATR M5 moyen ce jour-là — pour vérifier
    l'hypothèse "un jour calme (faible ATR) produit disproportionnellement plus de
    sorties early_exit" plutôt que de le déduire de quelques exemples visuels.

    L'ATR à l'entrée n'est PAS stocké sur le trade réel (sig.meta ne contient que
    rsi_m5/rsi_m15 — voir main.py::_open_trade) : on le retrouve en rechargeant les
    données M5 réelles couvrant la période des trades, une seule fois pour toute la
    période (même précaution anti rate-limit que run_walk_forward), puis en cherchant
    la dernière bougie M5 à ou avant chaque entry_time.

    Le résultat inclut "data_provider_used" (ex. "twelvedata", "yfinance",
    "synthetic") : load_m5_data() retombe silencieusement sur des données
    synthétiques si le vrai fournisseur échoue (voir CLAUDE.md — "avoid drawing
    conclusions from synthetic backtest results"). Si data_provider_used vaut
    "synthetic", la corrélation calculée ici ne reflète pas le vrai marché et ne
    doit pas être utilisée pour trancher l'hypothèse testée.

    Si le fallback synthétique a eu lieu, "data_provider_debug" donne la vraie
    cause : "backtest_key_configured" (TWELVEDATA_API_KEY_BACKTEST[_2] détecté ou
    non) et "errors" (dernière erreur par provider — voir
    data_provider.get_last_errors(), qui avalait silencieusement l'échec du fetch
    paginé avant ce correctif).

    _trades/_m5 : injection pour les tests (évite un vrai fetch réseau + DB).
    """
    trades = _trades if _trades is not None else db.get_closed_trades(symbol=symbol)
    if not trades:
        return {"days": [], "correlation_atr_vs_early_exit_pct": None,
                "note": "Aucun trade fermé trouvé pour ce symbole."}

    entry_dts = []
    for t in trades:
        raw = t.get("entry_ts_utc") or t.get("entry_time")
        if not raw:
            continue
        try:
            ts = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            entry_dts.append(ts)
        except Exception:
            continue
    if not entry_dts:
        return {"days": [], "correlation_atr_vs_early_exit_pct": None,
                "note": "Aucune date d'entrée exploitable."}

    data_provider_debug = None
    if _m5 is not None:
        m5 = _m5
        data_provider_used = "injected"
    else:
        start = (min(entry_dts) - timedelta(days=2)).date().isoformat()
        # Jamais au-delà de maintenant : le marché n'a pas encore produit ces
        # bougies, donc une marge en avant garantissait un déficit de couverture
        # (observé : 49j obtenus / 51j demandés, rejeté par le seuil strict).
        _end_dt = min(max(entry_dts) + timedelta(days=1), datetime.now(timezone.utc))
        end = _end_dt.date().isoformat()
        # Seuil assoupli : ce diagnostic fait des lookups ponctuels d'ATR (les
        # trous sont ignorés proprement plus bas), il n'a pas besoin de la
        # couverture continue qu'exige le walk-forward — un week-end à une borne
        # suffirait sinon à faire échouer 99% sur une plage de quelques semaines.
        raw_data = load_m5_data(start, end, symbol=symbol, min_coverage=0.85)
        if raw_data is None or len(raw_data) == 0:
            return {"days": [], "correlation_atr_vs_early_exit_pct": None,
                    "note": "Impossible de recharger les données M5 pour cette période."}
        data_provider_used = raw_data.attrs.get("provider", "unknown")
        m5 = add_indicators(raw_data)
        if data_provider_used == "synthetic":
            # Diagnostic de la vraie cause du fallback — voir data_provider.get_last_errors(),
            # auparavant avalée silencieusement pour le fetch paginé (backtest range).
            _errs = _dp.get_last_errors()
            data_provider_debug = {
                "backtest_key_configured": _dp.has_backtest_key(),
                "errors": {k: v for k, v in _errs.items() if symbol in k or "twelvedata" in k},
            }

    m5_index = m5.index
    from collections import defaultdict as _dd
    by_day: dict = _dd(lambda: {"n": 0, "early_exit": 0, "atr_sum": 0.0, "atr_n": 0})

    for t in trades:
        raw = t.get("entry_ts_utc") or t.get("entry_time")
        if not raw:
            continue
        try:
            ts = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
        except Exception:
            continue
        day_key = t.get("date_cet") or ts.date().isoformat()
        by_day[day_key]["n"] += 1
        if t.get("exit_reason") == "early_exit":
            by_day[day_key]["early_exit"] += 1

        pos = m5_index.searchsorted(ts, side="right") - 1
        if 0 <= pos < len(m5):
            atr_val = m5["atr"].iloc[pos] if "atr" in m5.columns else None
            if atr_val is not None and atr_val == atr_val:  # exclut NaN
                by_day[day_key]["atr_sum"] += float(atr_val)
                by_day[day_key]["atr_n"] += 1

    days = []
    for day_key in sorted(by_day.keys()):
        v = by_day[day_key]
        days.append({
            "day": day_key,
            "n": v["n"],
            "early_exit_pct": round(v["early_exit"] / v["n"] * 100, 1) if v["n"] else 0.0,
            "avg_atr": round(v["atr_sum"] / v["atr_n"], 3) if v["atr_n"] else None,
        })

    correlation = None
    valid = [d for d in days if d["avg_atr"] is not None and d["n"] >= 2]
    if len(valid) >= 3:
        import statistics as _st
        try:
            correlation = round(_st.correlation(
                [d["avg_atr"] for d in valid], [d["early_exit_pct"] for d in valid]), 3)
        except Exception:
            correlation = None

    return {"days": days, "correlation_atr_vs_early_exit_pct": correlation,
            "data_provider_used": data_provider_used,
            "data_provider_debug": data_provider_debug}


def diag_real_trades_early_exit_by_hour(symbol: str = "XAUUSD",
                                         _trades: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Diagnostic sur les VRAIS trades déjà exécutés : taux d'early_exit par heure
    CET d'entrée. Suite à diag_real_trades_by_day_volatility (ATR moyen du jour ↔
    early_exit : corrélation quasi nulle, 0.019, sur données réelles confirmées
    twelvedata — pas de lien avec la volatilité journalière). Teste si le
    phénomène dépend plutôt du moment précis de la journée (ex. ouverture Londres
    8h, creux 15h NY) plutôt que du niveau de volatilité moyen du jour — cohérent
    avec les écarts déjà observés par heure sur WR/PnL dans le rapport historique.
    Ne nécessite aucun refetch réseau : hour_cet est déjà calculé sur chaque trade
    par db.get_closed_trades().

    _trades : injection pour les tests (évite un vrai accès DB).
    """
    trades = _trades if _trades is not None else db.get_closed_trades(symbol=symbol)
    if not trades:
        return {"hours": [], "note": "Aucun trade fermé trouvé pour ce symbole."}

    from collections import defaultdict as _dd
    by_hour: dict = _dd(lambda: {"n": 0, "early_exit": 0})

    for t in trades:
        h = t.get("hour_cet")
        if h is None:
            continue
        by_hour[h]["n"] += 1
        if t.get("exit_reason") == "early_exit":
            by_hour[h]["early_exit"] += 1

    hours = []
    for h in sorted(by_hour.keys()):
        v = by_hour[h]
        hours.append({
            "hour": h,
            "n": v["n"],
            "early_exit_pct": round(v["early_exit"] / v["n"] * 100, 1) if v["n"] else 0.0,
        })

    return {"hours": hours}


def _diag_tp1_to_tp2(trades: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """p(TP2 | TP1 atteint) et le seuil au-delà duquel supprimer le passage à
    breakeven après TP1 devient gagnant.

    Pourquoi ce chiffre. Le walk-forward montre un WR > 50 % avec un PF < 1 : les
    entrées sélectionnent correctement, c'est la géométrie des sorties qui perd. Après
    TP1, la moitié de la position est encaissée à TP1_R et le SL passe à l'entrée :
    le trade rapporte alors TP1_R × ratio, quoi qu'il arrive ensuite. Sans ce
    déplacement, la moitié restante va soit à TP2, soit au SL plein.

    Espérance sans BE, en R, avec r1=TP1_R, r2=TP2_R, c=fraction soldée à TP1 :
        gain_tp1 = r1 × c        (déjà acquis dans les deux cas)
        sans BE  = gain_tp1 + (1-c) × [ p × r2 − (1-p) × 1 ]
        avec BE  = gain_tp1
    Le second terme est positif ssi p > 1 / (r2 + 1).

    Avec les valeurs par défaut (r2 = 1.8) le seuil vaut 1/2.8 ≈ 35.7 %, et il ne
    dépend ni de TP1_R ni de la fraction soldée — seulement de TP2_R. Retirer le BE
    n'a donc de sens que si la proportion observée dépasse ce seuil ; en dessous, le
    BE protège un gain réel et le problème est ailleurs (niveau de TP1, fraction
    soldée, distance du SL).

    Retourne None si aucun trade n'atteint TP1 (rien à conditionner).
    """
    reached_tp1 = [t for t in trades if t.get("tp1_reached")]
    if not reached_tp1:
        return None

    n_tp1 = len(reached_tp1)
    n_tp2 = sum(1 for t in reached_tp1 if t.get("exit_reason") == "tp2")
    p = n_tp2 / n_tp1

    tp2_r = float(getattr(strategy, "TP2_R", 1.8))
    seuil = 1.0 / (tp2_r + 1.0)

    return {
        "n_trades":        len(trades),
        "n_tp1_reached":   n_tp1,
        "n_tp2_reached":   n_tp2,
        "p_tp2_given_tp1": round(p * 100, 1),
        "seuil_pct":       round(seuil * 100, 1),
        "tp2_r":           tp2_r,
        # Gain (en R par trade ayant atteint TP1) attendu en retirant le BE. Négatif =
        # le BE actuel est le bon choix.
        "gain_r_sans_be":  round((1 - _tp1_close_ratio()) * (p * tp2_r - (1 - p)), 3),
        "retirer_be_favorable": bool(p > seuil),
    }


def _tp1_close_ratio() -> float:
    return float(getattr(strategy, "TP1_CLOSE_RATIO", 0.5))


# Niveaux de TP2 candidats, en multiples de R.
_MFE_GRID = (1.0, 1.25, 1.5, 1.8, 2.0, 2.5, 3.0, 4.0)


def _diag_mfe_distribution(trades: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Distribution du MFE (plus haute excursion favorable, en R) et espérance de la
    seconde moitié de position pour chaque niveau de TP2 candidat.

    Principe. `mfe_r` est le maximum atteint en faveur du trade avant sa sortie. Donc
    `MFE >= x` équivaut exactement à « le prix a touché x avant de sortir » : la
    proportion de trades vérifiant ça EST le taux de touche d'un TP placé à x, à SL
    identique. On peut donc évaluer un TP2 sans relancer de simulation.

    Espérance de la seconde moitié (celle qui court après TP1), sans passage à
    breakeven, pour un TP2 candidat x :
        E(x) = p(x) × x − (1 − p(x))        avec p(x) = P(MFE >= x | TP1 atteint)
    Le maximum de E sur la grille indique où placer TP2. E(1.8) redonne par
    construction le calcul de _diag_tp1_to_tp2().

    CENSURE — limite importante. Un trade qui atteint TP2 est clôturé là : son MFE
    n'est jamais enregistré au-delà. Les points de grille situés au-dessus du TP2
    réellement utilisé pendant le run sont donc sous-estimés, et marqués
    `fiable: False`. Pour explorer des TP2 plus lointains, relancer un walk-forward
    avec TP2_R très haut (ex. 10) et BE_AFTER_TP1=false : les trades courent alors
    jusqu'au SL ou au timeout et le MFE est observé librement.

    Retourne None si aucun trade n'a de MFE exploitable.
    """
    tp1_mfe = [float(t["mfe_r"]) for t in trades
               if t.get("tp1_reached") and t.get("mfe_r") is not None]
    if not tp1_mfe:
        return None

    censure = float(getattr(strategy, "TP2_R", 1.8))
    tp1_r = float(getattr(strategy, "TP1_R", 0.7))
    n = len(tp1_mfe)

    niveaux = []
    for x in _MFE_GRID:
        if x <= tp1_r:
            continue  # en deçà de TP1 : déjà encaissé, la question ne se pose pas
        p = sum(1 for m in tp1_mfe if m >= x) / n
        niveaux.append({
            "tp2_r":       x,
            "p_atteint":   round(p * 100, 1),
            "esperance_r": round(p * x - (1 - p), 3),
            # Au-delà du TP2 du run, les trades ont été clôturés avant de pouvoir
            # aller plus loin : le taux est un plancher, pas une mesure.
            "fiable":      bool(x <= censure),
        })

    fiables = [lv for lv in niveaux if lv["fiable"]]
    meilleur = max(fiables, key=lambda lv: lv["esperance_r"]) if fiables else None

    ordered = sorted(tp1_mfe)
    def _q(q: float) -> float:
        pos = (len(ordered) - 1) * q
        lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
        return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo), 2)

    return {
        "n_tp1_reached":   n,
        "mfe_median_r":    _q(0.5),
        "mfe_p75_r":       _q(0.75),
        "mfe_p90_r":       _q(0.90),
        "censure_r":       censure,
        "niveaux":         niveaux,
        "meilleur_tp2_r":  meilleur["tp2_r"] if meilleur else None,
        "meilleur_esperance_r": meilleur["esperance_r"] if meilleur else None,
        # True = le meilleur TP2 fiable est le plus haut testable, donc l'optimum est
        # peut-être au-delà de la censure : un run à TP2_R élevé est nécessaire.
        "optimum_possiblement_au_dela": bool(
            meilleur is not None and meilleur["tp2_r"] == max(lv["tp2_r"] for lv in fiables)
        ),
    }


# Multiplicateurs de SL candidats, en fraction de la distance actuelle.
_MAE_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def _diag_mae_distribution(trades: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Distribution du MAE (pire excursion défavorable, en R) — ce qu'un SL plus serré
    aurait touché.

    Motivation. Le run H1 a montré un MFE médian qui s'écrase (1.4-1.7R en M5 contre
    0.75-0.92R en H1) : le SL s'élargit avec l'ATR, mais le mouvement qui suit ne suit
    pas proportionnellement. La règle `SL = 1.8 × ATR` n'a jamais été testée.

    Ce que ce diagnostic calcule EXACTEMENT. `mae_r` étant la pire excursion contre le
    trade avant sa sortie, `MAE >= f` équivaut à « le prix a atteint f×R contre nous à
    un moment ». Donc pour un SL placé à f fois la distance actuelle :
      * `p_touche`          = part des trades que ce SL aurait touchée
      * `p_touche_gagnants` = part des GAGNANTS actuels qu'il aurait tués
      * `p_tp1_atteint`     = part des trades atteignant le TP1 rapproché (les TP étant
                              des multiples de R, resserrer le SL les rapproche aussi)

    Ce qu'il NE calcule PAS, volontairement : aucune espérance, aucun PF attendu.
    Contrairement au cas du TP2, MAE et MFE ne sont pas ordonnés — on sait qu'un trade
    a touché −0.6R et +1.3R, pas lequel est arrivé en premier. Un trade tué par un SL
    resserré peut avoir déjà encaissé TP1 avant, ou non ; rien dans les logs ne permet
    de trancher. Toute formule d'espérance bâtie là-dessus serait fausse — c'est
    exactement l'erreur commise sur _diag_mfe_distribution, dont le `−1R` pour tout
    trade n'atteignant pas TP2 ignorait les sorties intermédiaires et inversait la
    conclusion. Seul un walk-forward mesure l'effet réel ; ce tableau sert à choisir
    les valeurs à tester, pas à prédire leur résultat.

    Retourne None si aucun trade n'a de MAE exploitable.
    """
    vals = [(float(t["mae_r"]), bool(t.get("won")))
            for t in trades if t.get("mae_r") is not None]
    if not vals:
        return None

    mfe = [float(t["mfe_r"]) for t in trades if t.get("mfe_r") is not None]
    n = len(vals)
    wins = [m for m, won in vals if won]
    tp1_r = float(getattr(strategy, "TP1_R", 0.7))

    niveaux = []
    for f in _MAE_GRID:
        touche = sum(1 for m, _ in vals if m >= f) / n
        touche_win = (sum(1 for m in wins if m >= f) / len(wins)) if wins else None
        tp1_new = (sum(1 for x in mfe if x >= tp1_r * f) / len(mfe)) if mfe else None
        niveaux.append({
            "sl_mult":            f,
            "p_touche":           round(touche * 100, 1),
            "p_touche_gagnants":  round(touche_win * 100, 1) if touche_win is not None else None,
            "p_tp1_atteint":      round(tp1_new * 100, 1) if tp1_new is not None else None,
        })

    ordered = sorted(m for m, _ in vals)
    def _q(q: float) -> float:
        pos = (len(ordered) - 1) * q
        lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
        return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo), 2)

    ordered_wins = sorted(wins)
    def _qw(q: float) -> Optional[float]:
        if not ordered_wins:
            return None
        pos = (len(ordered_wins) - 1) * q
        lo, hi = int(pos), min(int(pos) + 1, len(ordered_wins) - 1)
        return round(ordered_wins[lo] + (ordered_wins[hi] - ordered_wins[lo]) * (pos - lo), 2)

    return {
        "n_trades":          n,
        "n_gagnants":        len(wins),
        "mae_median_r":      _q(0.5),
        "mae_p90_r":         _q(0.90),
        # Le chiffre qui porte l'hypothèse : si les gagnants ne descendent presque
        # jamais bas, la distance de SL actuelle achète une protection inutile — et
        # gonfle le R, ce qui écrase mécaniquement tous les multiples de R.
        "mae_gagnants_median_r": _qw(0.5),
        "mae_gagnants_p90_r":    _qw(0.90),
        "niveaux":           niveaux,
    }


def diag_real_trades_duration(symbol: str = "XAUUSD",
                              _trades: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Diagnostic sur les VRAIS trades déjà exécutés : durée de vie observée,
    globale et par motif de sortie. Répond à « combien de temps un trade reste-t-il
    ouvert en live ? » avec l'historique plutôt qu'avec la valeur théorique du
    plafond.

    Deux raisons de mesurer au lieu de déduire :
      * MAX_TRADE_MINUTES vaut 75, pas 45 comme documenté longtemps — le plafond
        réel est donc 1h15 ;
      * la boucle de trading suspend TOUTE la gestion de position tant que le
        fournisseur de données est en repli synthétique (main.py — `continue`
        avant le bloc « Manage open position », pour ne jamais fermer sur un prix
        simulé). Le timeout n'est pas raté, il est différé : la position se ferme
        au retour des données réelles, mais sa durée totale dépasse alors le
        plafond de la durée de la coupure. `over_cap` compte exactement ces cas.

    duration_min est écrit sur chaque trade à la clôture (main.py::_finalize_trade),
    donc aucun refetch réseau n'est nécessaire ici.

    _trades : injection pour les tests (évite un vrai accès DB).
    """
    trades = _trades if _trades is not None else db.get_closed_trades(symbol=symbol)
    durations = [float(t["duration_min"]) for t in (trades or [])
                 if t.get("duration_min") is not None]
    if not durations:
        return {"n": 0, "by_exit_reason": [], "note": "Aucun trade fermé avec durée enregistrée."}

    cap = float(getattr(strategy, "MAX_TRADE_MINUTES", 75))

    def _pct(xs: List[float], q: float) -> float:
        s = sorted(xs)
        # Interpolation linéaire — évite qu'un petit échantillon renvoie
        # systématiquement la valeur max sur un percentile haut.
        pos = (len(s) - 1) * q
        lo, hi = int(pos), min(int(pos) + 1, len(s) - 1)
        return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 1)

    from collections import defaultdict as _dd
    by_reason: dict = _dd(list)
    for t in trades or []:
        if t.get("duration_min") is not None:
            by_reason[t.get("exit_reason") or "inconnu"].append(float(t["duration_min"]))

    rows = []
    for reason, ds in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
        rows.append({
            "exit_reason": reason,
            "n": len(ds),
            "pct": round(len(ds) / len(durations) * 100, 1),
            "avg_min": round(sum(ds) / len(ds), 1),
            "median_min": _pct(ds, 0.5),
            "max_min": round(max(ds), 1),
        })

    # Marge de tolérance : la boucle tourne toutes les ~5 s, donc un dépassement
    # d'une poignée de secondes est normal et ne signale aucune anomalie.
    over = [d for d in durations if d > cap + 1.0]
    return {
        "n": len(durations),
        "max_trade_minutes": cap,
        "avg_min": round(sum(durations) / len(durations), 1),
        "median_min": _pct(durations, 0.5),
        "p90_min": _pct(durations, 0.9),
        "max_min": round(max(durations), 1),
        "over_cap_n": len(over),
        "over_cap_pct": round(len(over) / len(durations) * 100, 1),
        "over_cap_max_min": round(max(over), 1) if over else None,
        "by_exit_reason": rows,
    }


# --------------------------------------------------------------------------- #
# Walk-forward : robustesse sur N fenêtres indépendantes
# --------------------------------------------------------------------------- #
def run_walk_forward(
    start: str,
    end: str,
    n_splits: int = 4,
    symbol: str = "XAUUSD",
    capital: float = 10_000.0,
    risk_pct: float = 5.0,
    strategy_mode: str = "A",
    extra_overrides: Optional[Dict[str, Any]] = None,
    timeframe_set: str = "M5",
) -> Dict[str, Any]:
    """
    Divise start→end en n_splits fenêtres indépendantes de même durée.
    Chaque fenêtre tourne en isolation totale (gate fraîche, write_to_db=False).

    Retourne par fenêtre : n_trades, win_rate, profit_factor, net_pnl,
    plus des métriques de cohérence globales (avg_pf, std_pf, is_robust).

    Règle d'or : si PF est cohérent (>1 dans ≥75% des fenêtres et std_pf<0.3),
    la stratégie est robuste et non overfittée.
    """
    import statistics as _st
    from datetime import date as _date, timedelta as _td
    import dateutil.parser as _dparse

    start_dt   = _dparse.parse(start).date()
    end_dt     = _dparse.parse(end).date()
    total_days = (end_dt - start_dt).days
    seg_days   = total_days // n_splits

    # Un seul appel réseau pour toute la période, puis découpage local par fenêtre —
    # n_splits fenêtres = n_splits appels indépendants auparavant, ce qui déclenchait
    # le rate-limit du fournisseur dès la 3e requête enchaînée (même correctif que
    # pretrain_es.py::run_walkforward_es, voir son commentaire). Une fenêtre retombée
    # en synthétique invalide déjà la robustesse ; ce fetch unique élimine le risque
    # qu'une fenêtre tombe en synthétique simplement parce qu'elle arrive en fin de
    # séquence, après que les fenêtres précédentes ont épuisé le quota.
    _tf_set = TIMEFRAME_SETS.get(timeframe_set, TIMEFRAME_SETS["M5"])
    full_raw = load_m5_data(start, end, symbol=symbol, interval=_tf_set["base"])
    full_source = full_raw.attrs.get("provider", "unknown")

    windows = []
    for k in range(n_splits):
        seg_start = (start_dt + _td(days=k * seg_days)).isoformat()
        seg_end   = end if k == n_splits - 1 else (start_dt + _td(days=(k + 1) * seg_days)).isoformat()
        window_raw = full_raw.loc[seg_start:seg_end]
        try:
            r = run_pretrain(
                start=seg_start, end=seg_end,
                symbol=symbol, capital=capital, risk_pct=risk_pct,
                strategy_mode=strategy_mode, reset=True,
                extra_overrides=extra_overrides,
                write_to_db=False,
                timeframe_set=timeframe_set,
                _raw_data=(window_raw, full_source),
            )
            n_sl = r.get("false_stops", {}).get("n_sl_direct", 0)
            windows.append({
                "window":        k + 1,
                "period":        f"{seg_start} → {seg_end}",
                "n_trades":      r["n_trades"],
                "win_rate":      r["win_rate"],
                "profit_factor": r["profit_factor"],
                "net_pnl":       r["net_pnl"],
                "sl_direct_pct": round(n_sl / max(r["n_trades"], 1) * 100, 1),
                # Diagnostic : pourquoi si peu (ou pas) de trades sur cette fenêtre —
                # rejets par étape du pipeline + couverture réelle des données.
                "rejection_counts": r.get("rejection_counts", {}),
                "bars":             r.get("data_coverage", {}).get("bars"),
                "data_coverage":    r.get("data_coverage", {}),
                # Signature de régime — pour comparer les fenêtres entre elles
                # (une fenêtre à PF bas a-t-elle un ADX H1 plus faible, un biais
                # directionnel plus marqué, etc.)
                "regime_signature": r.get("regime_signature"),
                "efficiency_ratio_h1": r.get("efficiency_ratio_h1"),
                # SL_direct vs TP2 — quelles conditions séparent les trades perdants des
                # gagnants sur CETTE fenêtre (pas de moyenne globale multi-fenêtres).
                "indicator_diagnostic": r.get("indicator_diagnostic"),
                # p(TP2 | TP1) vs son seuil de rentabilité — dit si retirer le
                # passage à breakeven après TP1 peut aider, avant de le tester.
                "diag_tp1_to_tp2":     r.get("diag_tp1_to_tp2"),
                # Distribution du MFE -> TP2 optimal, calculé sans relancer de run.
                "diag_mfe_distribution": r.get("diag_mfe_distribution"),
                # Ce qu'un SL plus serré aurait touché. Aucune espérance : MAE et
                # MFE ne sont pas ordonnés (voir _diag_mae_distribution).
                "diag_mae_distribution": r.get("diag_mae_distribution"),
            })
        except Exception as exc:
            windows.append({
                "window": k + 1,
                "period": f"{seg_start} → {seg_end}",
                "error":  str(exc),
            })

    valid_pfs = [
        w["profit_factor"] for w in windows
        if "profit_factor" in w and w.get("n_trades", 0) >= 5
    ]

    avg_pf = round(sum(valid_pfs) / len(valid_pfs), 3) if valid_pfs else 0.0
    std_pf = round(_st.stdev(valid_pfs), 3) if len(valid_pfs) >= 2 else 0.0
    pct_ok = round(sum(1 for pf in valid_pfs if pf > 1.0) / len(valid_pfs) * 100, 1) if valid_pfs else 0.0

    return {
        "windows":         windows,
        "n_splits":        n_splits,
        "timeframe_set":   timeframe_set,
        "is_robust":       bool(valid_pfs) and pct_ok >= 75 and std_pf < 0.30,
        "avg_pf":          avg_pf,
        "min_pf":          round(min(valid_pfs), 3) if valid_pfs else 0.0,
        "max_pf":          round(max(valid_pfs), 3) if valid_pfs else 0.0,
        "std_pf":          std_pf,
        "pct_profitable":  pct_ok,
        "extra_overrides": extra_overrides or {},
        "regime_comparison": _compare_window_regimes(windows),
    }
