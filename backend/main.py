"""
main.py
=======
FastAPI application for the XAU/USD scalping bot.

Responsibilities
----------------
- Run a background trading loop (paper by default) that:
    * resamples M5 -> M15/H1, computes indicators,
    * checks session / news / risk gates,
    * evaluates the strategy, opens/manages positions per market,
    * persists trades + equity to SQLite,
    * pushes live state to the dashboard over WebSocket.
- Expose REST endpoints for state, chart data, trades, settings, mode
  switching (with double confirmation for live) and backtests.

Run:
    uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import sys
import os
# Ensure backend/ is on sys.path regardless of working directory (Railway fix)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import asyncio
import json
import logging
import os
import threading
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, date, timezone, timedelta
from typing import Optional, Dict, Any, List

logger = logging.getLogger("main")

import pandas as pd
from fastapi import (FastAPI, WebSocket, WebSocketDisconnect, HTTPException,
                     Depends, UploadFile, File, Form)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel


# --------------------------------------------------------------------------- #
# Telegram notifications (optional — set TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID)
# --------------------------------------------------------------------------- #
def _telegram_configured() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
                and os.environ.get("TELEGRAM_CHAT_ID", "").strip())


def _telegram_post(message: str) -> Optional[str]:
    """Envoie le message. Renvoie None si Telegram l'a accepté, sinon le motif."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return "TELEGRAM_BOT_TOKEN ou TELEGRAM_CHAT_ID vide dans .env"
    try:
        payload = json.dumps({"chat_id": chat_id, "text": message, "parse_mode": "HTML"})
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data=payload.encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=5)
        return None
    except urllib.error.HTTPError as e:
        # 401 = jeton faux ; 400 « chat not found » = mauvais chat ID, ou
        # conversation jamais ouverte avec le bot (lui écrire /start d'abord).
        try:
            detail = json.loads(e.read().decode()).get("description", "")
        except Exception:
            detail = ""
        return f"Telegram a refusé ({e.code}) {detail}".strip()
    except Exception as e:  # réseau, délai…
        return f"Telegram injoignable : {e}"


def _send_telegram(message: str) -> None:
    err = _telegram_post(message)
    if err and _telegram_configured():
        logger.warning("[telegram] %s", err)

import database as db
from risk_manager import RiskManager, RiskDecision
from news_filter import NewsFilter
from macro_filter import MacroFilter
from broker import make_broker, Position, PaperBroker, ESPaperBroker
import strategy
from strategy import (add_indicators, evaluate, snapshot,
                       swing_levels, active_session, find_order_blocks)
import strategy_es
import levels as levels_mod
import feature_logger as _feat_log
from backtest import BacktestConfig, run_backtest
from optimizer import OptimizeConfig, run_optimize
from auth import create_access_token, get_current_user, verify_credentials
import cot_report
import retail_sentiment
import realtime_feed
import correlations as corr_engine
import finnhub_feed as _fh_module
from agent_manager import AgentManager
from live_agent import LiveAdaptiveAgent
from wf_monitor import WalkForwardMonitor
import agent_memory
from ml_gate import AdaptiveThresholds
import pretrain as _pretrain_module
import pretrain_es as _pretrain_es_module
import pretrain_es_h1 as _pretrain_es_h1_module
# researcher_agent / adaptive_agent désactivés (juillet 2026) — voir CLAUDE.md
# "Agents autonomes désactivés" : appliquaient des changements de strategy.* en
# live sans coordination avec live_agent.py ni entre eux, et sans walk-forward
# (researcher_agent validait sur 1 mois in-sample seul). Fichiers conservés mais
# non importés, même principe que llm_gate.py.


# Capital de départ dédié à ES, indépendant du capital XAU (settings["capital"]).
# ES a sa propre enveloppe de risque isolée (state.risk_es) — seuls risk_per_trade_pct/
# daily_stop_pct/max_trades_per_day sont partagés avec les autres marchés (voir
# _sync_shared_risk_settings ci-dessous), le capital lui-même reste propre à ES et évolue
# indépendamment via ses propres trades, à partir de ce montant.
ES_INITIAL_CAPITAL = 10_000.0


def _sync_shared_risk_settings(target: "RiskManager", source: "RiskManager") -> None:
    """Aligne risk_per_trade_pct/daily_stop_pct/max_trades_per_day de `target` sur
    `source` — sans toucher au capital (propre à chaque enveloppe isolée : ES via
    ES_INITIAL_CAPITAL, EUR via son propre capital de départ). Un sync_from_settings()
    complet écraserait le capital de la cible à chaque PATCH /api/settings. Prend les
    objets en paramètre (pas le global `state`) : appelée aussi depuis BotState.__init__,
    avant que `state` existe."""
    target.risk_per_trade_pct = source.risk_per_trade_pct
    target.daily_stop_pct = source.daily_stop_pct
    target.max_trades_per_day = source.max_trades_per_day


MARKET_CONFIG = {
    "XAUUSD": {
        # Stratégie C (balayage/récupération D1→H1→M15, strategy_sweep.py).
        # La A reste dans le code et reste testable en pretrain : elle n'est
        # simplement plus branchée sur l'or. Revenir en arrière = remettre "A"
        # sur cette seule ligne.
        #
        # ⚠️ AUCUN walk-forward n'a validé la C à ce jour. Décision humaine
        # explicite, prise en connaissance de cause : la A mesurait PF 0.89–1.03
        # sur 24 mois, donc perdante, mais la C n'est pas mesurée du tout. Le
        # seul chiffre disponible, le R:R médian de 0.59 au TP1 sur séries
        # simulées, penche du mauvais côté. À faire tourner en pretrain puis en
        # walk-forward dès que possible.
        "default_strategy": "C",
        "name": "XAU/USD",
        "atr_min": 0.8,
        "contract_size": 100.0,
        "spread_pips": 0.3,
        "slippage_pips": 0.1,
        "pip_size": 0.1,       # 1 pip XAU/USD = $0.10
    },
    "EURUSD": {
        "name": "EUR/USD",
        "atr_min": strategy.EURUSD_ATR_MIN,
        "contract_size": 100000.0,
        "spread_pips": 0.2,
        "slippage_pips": 0.05,
        "pip_size": 0.0001,    # 1 pip EUR/USD = 0.0001
        "default_strategy": "B",              # ICT Order Block (strategy_ict.py)
    },
    "ES": {
        "name": "ES (S&P 500 futures)",
        "atr_min": 0.0,           # filtre ATR interne désactivé par défaut (strategy_es.DEFAULTS["atr_min_pts"]=0)
        "contract_size": strategy_es.POINT_VALUE,   # 50$/point — P&L générique = tick math ES
        "spread_pips": 1.0,       # 1 tick d'écart (coût d'exécution, pas un paramètre de stratégie)
        "slippage_pips": 0.5,     # 0.5 tick
        "pip_size": strategy_es.TICK_SIZE,   # 0.25 pt = 1 tick
        "data_symbol": "SPY",     # pas de flux ES gratuit — proxy SPY×10, voir pretrain_es.py
        "price_scale": 10.0,
        "default_strategy": "ES",
        "max_duration_min": 45,   # 9 bougies M5 — cf. pretrain_es.py::MAX_TRADE_BARS
    },
}


@dataclass
class MarketState:
    symbol: str
    config: dict
    broker: Any
    position: Optional[Any] = None
    last_signal: Optional[Dict[str, Any]] = None
    last_snapshot: Dict[str, Any] = field(default_factory=dict)
    adaptive: Optional[Any] = None   # AdaptiveThresholds instance
    circuit_breaker_until: Optional[datetime] = None
    recent_results: List[bool] = field(default_factory=list)
    last_close_time: Optional[datetime] = None  # horodatage de la dernière fermeture
    # Per-instrument settings and daily counters (independent from global risk)
    inst_settings: dict = field(default_factory=dict)
    trades_today: int = 0
    pnl_today: float = 0.0
    daily_stopped: bool = False


# --------------------------------------------------------------------------- #
# App + global state
# --------------------------------------------------------------------------- #
app = FastAPI(title="XAU/USD Scalping Bot", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Built React frontend (produced by `npm run build` during nixpacks build phase)
_FRONTEND_DIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend", "dist")
_ASSETS_DIR = os.path.join(_FRONTEND_DIST, "assets")
if os.path.isdir(_ASSETS_DIR):
    app.mount("/assets", StaticFiles(directory=_ASSETS_DIR), name="frontend-assets")


class BotState:
    def __init__(self):
        db.init_db()
        self.settings = db.get_settings()
        # Sanitiser les valeurs corrompues (ex: daily_stop_pct à des millions % après amorçage)
        _sanitize = {}
        if float(self.settings.get("daily_stop_pct", 2.0)) > 10.0:
            _sanitize["daily_stop_pct"] = 2.0
        if int(self.settings.get("max_trades_per_day", 4)) > 10:
            _sanitize["max_trades_per_day"] = 4
        if _sanitize:
            self.settings = db.update_settings(_sanitize)
            logger.warning("[BotState] settings corrompus sanitisés: %s", _sanitize)

        # En mode amorçage : forcer bot_enabled=True (sans corrompre daily_stop_pct)
        if strategy.BOOTSTRAP_MODE:
            if not self.settings.get("bot_enabled", True):
                self.settings = db.update_settings({"bot_enabled": True})
        self.risk = RiskManager()
        self.risk.sync_from_settings(self.settings)
        # ES : mêmes risk_per_trade_pct/max_trades_per_day/daily_stop_pct que XAU/EUR,
        # mais un capital propre (ES_INITIAL_CAPITAL) — l'économie des contrats ES
        # (minimum 1 contrat, ~175$ de risque au SL par défaut) n'a aucun sens avec le
        # capital XAU/EUR (souvent ~1000$ de base) : 1 contrat représenterait ~17% du
        # capital au lieu du % de risque visé. Instance RiskManager à part, avec ses
        # propres compteurs de trades/jour et de blocage — une perte ES ne doit jamais
        # réduire la taille des positions XAU/EUR ni déclencher leur blocage, et
        # inversement — voir _risk_for()/state.risk_es dans la boucle de trading.
        self.risk_es = RiskManager()
        _sync_shared_risk_settings(self.risk_es, self.risk)
        self.risk_es.capital = ES_INITIAL_CAPITAL
        self.risk_es.equity_peak = ES_INITIAL_CAPITAL
        self.risk_es.start_equity_today = ES_INITIAL_CAPITAL
        # EUR/USD : enveloppe isolée elle aussi (4 trades/jour propres, indépendants de
        # XAU) — mais même échelle de capital que XAU (paire forex classique, pas
        # l'économie particulière des contrats ES), donc on part de settings["capital"]
        # comme XAU puis les deux évoluent séparément.
        self.risk_eur = RiskManager()
        self.risk_eur.sync_from_settings(self.settings)
        self.news = NewsFilter(window_minutes=30, currencies=("USD", "EUR"))
        self.macro = MacroFilter()
        self.alerts: List[Dict[str, Any]] = []
        self.bot_status = "EN VEILLE"     # ACTIF | EN VEILLE | BLOQUE
        self.bot_status_reason = ""
        self.lock = threading.Lock()

        active_markets = self.settings.get("active_markets", ["XAUUSD"])
        mode = self.settings.get("mode", "paper")
        self.market_states: Dict[str, MarketState] = {}
        for sym in active_markets:
            cfg = MARKET_CONFIG.get(sym, MARKET_CONFIG["XAUUSD"])
            inst = db.get_instrument_settings(sym)
            broker = make_broker(
                mode, sym,
                inst.get("spread_pips", cfg["spread_pips"]),
                inst.get("slippage_pips", cfg["slippage_pips"]),
                cfg["contract_size"],
                cfg.get("pip_size", 0.1),
                data_symbol=cfg.get("data_symbol"),
                price_scale=cfg.get("price_scale", 1.0),
                paper_broker_cls=ESPaperBroker if sym == "ES" else PaperBroker,
            )
            ms = MarketState(symbol=sym, config=cfg, broker=broker)
            ms.inst_settings = inst
            ms.adaptive = AdaptiveThresholds(
                atr_min_default=cfg["atr_min"], symbol=sym
            )
            self.market_states[sym] = ms

        # One-time migration: sync XAUUSD global bad_hours → instrument_settings
        _saved_bh = self.settings.get("bad_hours_cet")
        _xau_ms = self.market_states.get("XAUUSD")
        if _xau_ms is not None and _saved_bh is not None:
            _xau_ms.inst_settings = db.update_instrument_settings(
                "XAUUSD", {"bad_hours_cet": sorted(_saved_bh)}
            )

        self.pattern_weights: Dict = db.get_pattern_stats()
        self._current_day: Optional[str] = None
        self._hydrate_today()
        self._restore_open_positions()

        # Agent IA — perpetual optimisation (backtest-based, EURUSD only)
        self.agent = AgentManager(self)
        self.agent.load_saved_config()
        self.agent.start()

        # Agent live adaptatif — apprend uniquement des vrais trades paper XAUUSD
        self.live_agent = LiveAdaptiveAgent(symbol="XAUUSD")

        # Walk-forward automatique périodique — diagnostic seul, ne modifie jamais
        # strategy.* (contrairement aux agents désactivés ci-dessous)
        self.wf_monitor = WalkForwardMonitor(symbol="XAUUSD")

        # researcher / adaptive désactivés — voir note d'import plus haut et CLAUDE.md
        self.researcher = None
        self.adaptive = None

        # En BOOTSTRAP_MODE : débloquer le risk au démarrage (stop journalier non pertinent)
        if strategy.BOOTSTRAP_MODE and self.risk.blocked:
            self.risk.blocked = False
            self.risk.block_reason = ""
            db.update_daily(db.today_utc(), {"blocked": 0})

    def _restore_open_positions(self):
        """On restart, rebuild in-memory Position objects from DB open trades."""
        from broker import Position
        open_trades = db.get_open_trades()
        for t in open_trades:
            sym = t.get("symbol", "XAUUSD")
            ms = self.market_states.get(sym)
            if ms is None and t.get("mode", "paper") == "paper":
                # Marché retiré de active_markets (ex. ES et EUR/USD coupés le
                # 30/11/2026) : plus aucune boucle ne gérerait ce trade, il resterait
                # « ouvert » pour toujours. Clôturé au prix d'entrée (P&L 0, paper
                # uniquement), avec un motif explicite plutôt qu'un résultat inventé.
                db.update_trade(t["id"], {
                    "exit_time": datetime.now(timezone.utc).isoformat(),
                    "exit_price": t.get("entry_price"),
                    "pnl": 0.0, "pnl_pct": 0.0,
                    "status": "closed",
                    "exit_reason": "marche_desactive",
                })
                logger.warning("[BotState] trade paper %s #%s clôturé : marché désactivé",
                               sym, t["id"])
                continue
            if ms is None or ms.position is not None:
                continue
            try:
                # Inject trade_id into meta so _finalize_trade can update the
                # correct DB row (trade_id is only held in memory normally).
                recovered_meta = {**t.get("meta", {}), "trade_id": t["id"]}
                ms.position = Position(
                    ticket=t.get("meta", {}).get("ticket", t["id"]),
                    direction=t["direction"],
                    entry=float(t["entry_price"]),
                    volume=float(t["volume"]),
                    stop_loss=float(t["stop_loss"]),
                    take_profit1=float(t["take_profit1"]),
                    take_profit2=float(t["take_profit2"]),
                    open_time=datetime.fromisoformat(t["entry_time"]),
                    meta=recovered_meta,
                    session=t.get("session", ""),
                )
                logger.info("[BotState] position restaurée: %s %s @ %s (trade_id=%s)",
                            sym, t["direction"], t["entry_price"], t["id"])
            except Exception:
                traceback.print_exc()

    def _hydrate_today(self):
        today = db.today_utc()
        daily = db.get_or_create_daily(today, self.risk.capital)
        # ES et EUR exclus : leur comptabilité journalière est isolée dans
        # self.risk_es / self.risk_eur (voir plus bas) — les laisser fuiter ici
        # contaminerait le compteur trades_today/pnl_today de XAU (self.risk).
        trades = [t for t in db.get_trades_for_day(today, mode=self.settings.get("mode"))
                  if t.get("symbol") not in ("ES", "EURUSD")]
        closed = [t for t in trades if t["status"] == "closed"]
        pnl = sum(t.get("pnl") or 0.0 for t in closed)
        self.risk.hydrate_day(
            trades_today=len(trades),
            pnl_today=pnl,
            start_equity=daily["start_equity"],
            blocked=bool(daily["blocked"]),
        )
        # ES : compteur/jour et blocage entièrement séparés, contre un capital
        # dédié (self.risk_es.capital) — jamais contre l'equity XAU.
        es_trades = db.get_trades_for_day_by_symbol(today, "ES", mode=self.settings.get("mode"))
        es_closed = [t for t in es_trades if t["status"] == "closed"]
        es_pnl = sum(t.get("pnl") or 0.0 for t in es_closed)
        self.risk_es.hydrate_day(
            trades_today=len(es_trades),
            pnl_today=es_pnl,
            start_equity=self.risk_es.capital,
            blocked=False,
        )
        # EUR/USD : même isolation que ES, contre son propre capital
        # (self.risk_eur.capital) — jamais contre l'equity XAU.
        eur_trades = db.get_trades_for_day_by_symbol(today, "EURUSD", mode=self.settings.get("mode"))
        eur_closed = [t for t in eur_trades if t["status"] == "closed"]
        eur_pnl = sum(t.get("pnl") or 0.0 for t in eur_closed)
        self.risk_eur.hydrate_day(
            trades_today=len(eur_trades),
            pnl_today=eur_pnl,
            start_equity=self.risk_eur.capital,
            blocked=False,
        )
        # Per-instrument hydration
        _start_eq = daily.get("start_equity") or self.risk.capital
        for sym, ms in self.market_states.items():
            sym_trades = db.get_trades_for_day_by_symbol(today, sym, mode=self.settings.get("mode"))
            sym_closed = [t for t in sym_trades if t["status"] == "closed"]
            ms.trades_today = len(sym_trades)
            ms.pnl_today = sum(t.get("pnl") or 0.0 for t in sym_closed)
            ms.daily_stopped = False
            _inst_stop_pct = ms.inst_settings.get("daily_stop_pct", 2.0)
            if sym == "ES":
                _base_eq = self.risk_es.capital
            elif sym == "EURUSD":
                _base_eq = self.risk_eur.capital
            else:
                _base_eq = _start_eq
            if _base_eq > 0 and ms.pnl_today <= -abs(_base_eq * _inst_stop_pct / 100.0):
                ms.daily_stopped = True
        self._current_day = today

    def push_alert(self, kind: str, message: str):
        self.alerts.append({
            "kind": kind, "message": message,
            "ts": datetime.now(timezone.utc).isoformat(),
        })
        self.alerts = self.alerts[-30:]


state = BotState()


# --------------------------------------------------------------------------- #
# WebSocket manager
# --------------------------------------------------------------------------- #
class WSManager:
    def __init__(self):
        self.active: List[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, payload: Dict[str, Any]):
        dead = []
        msg = json.dumps(payload, default=str)
        for ws in self.active:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


ws_manager = WSManager()


# --------------------------------------------------------------------------- #
# Market context builder
# --------------------------------------------------------------------------- #
# Bougies M5 sur lesquelles le contexte live est construit. Les frames M15/H1/H4 en
# sont resamplées, donc cette valeur détermine la longueur des séries supérieures :
#
#   500 M5  ->   43 bougies H1  ->  65 % de l'"EMA200 H1" n'est que la valeur d'amorce
#  5000 M5  ->  421 bougies H1  ->   1.5 %
#
# ema() est un ewm(span=200) sans min_periods : il renvoie toujours un nombre, même
# avec 43 bougies — l'EMA200/EMA50 H1 était donc dominée par le prix d'il y a deux
# jours, alors que le biais H1 (EMA50 vs EMA200) et TREND_BIAS_DISTANCE en dépendent
# directement. Le pretrain/walk-forward, lui, resample toute la période et obtient
# des milliers de bougies H1 : live et backtest ne calculaient pas le même biais.
#
# Coût mesuré : +4.6 ms par tick (boucle à 5 s) et aucun appel API supplémentaire —
# MarketData._fetch() récupérait déjà une série longue en une requête, dont
# build_context ne gardait que les 500 dernières bougies.
#
# Limite connue : H4 reste à ~109 bougies (33 % d'amorce). H4_TREND_FILTER_ENABLED
# vaut False par défaut, donc H4 n'est pas sur le chemin de décision live ; le rendre
# fiable demanderait ~20 000 bougies M5, au-delà du plafond `outputsize` d'un fetch.
CONTEXT_BARS_M5 = 5000

# En dessous de ce nombre de bougies H1, l'EMA200 H1 garde trop de poids sur sa valeur
# d'amorce pour que le biais soit fiable. Sert uniquement d'alerte/diagnostic — aucune
# décision de trading n'est bloquée dessus (une coupure du fournisseur ne doit pas
# arrêter le bot silencieusement).
H1_BARS_MIN_RELIABLE = 250

# Alerte "contexte H1 court" : une fois par transition et par symbole, pas à chaque
# tick de 5 s (même précaution que l'alerte données synthétiques).
_h1_short_warned: Dict[str, bool] = {}


def build_context(broker):
    """Return (m5, m15, h1, h4) indicator-ready frames from the given broker feed."""
    m5_raw = broker.get_rates_m5(CONTEXT_BARS_M5)
    m5 = add_indicators(m5_raw)
    agg = {"open": "first", "high": "max", "low": "min",
           "close": "last", "volume": "sum"}
    m15 = add_indicators(
        m5_raw.resample("15min", label="right", closed="right").agg(agg).dropna())
    h1 = add_indicators(
        m5_raw.resample("60min", label="right", closed="right").agg(agg).dropna())
    h4 = add_indicators(
        m5_raw.resample("240min", label="right", closed="right").agg(agg).dropna())
    return m5, m15, h1, h4


def build_context_es(broker):
    """ES : mêmes noms de colonnes que build_context() mais calculées via
    strategy_es.add_indicators() — le VWAP y reset à minuit ET (pas UTC), voir
    le commentaire dans strategy_es.py. Réutiliser add_indicators() de la Strat
    A donnerait un VWAP faux qui bloquerait silencieusement les LONG ES."""
    m5_raw = broker.get_rates_m5(CONTEXT_BARS_M5)
    m5 = strategy_es.add_indicators(m5_raw)
    agg = {"open": "first", "high": "max", "low": "min",
           "close": "last", "volume": "sum"}
    h1_raw = m5_raw.resample("60min", label="right", closed="right").agg(agg).dropna()
    h1 = strategy_es.add_indicators(h1_raw)
    return m5, h1


def _es_signal_to_dataclass(sig: dict, now: datetime, max_duration_min: int) -> strategy.Signal:
    """Convertit le dict retourné par strategy_es.evaluate() en Signal générique
    (même forme que Strat A/B) pour réutiliser _open_trade() sans changement."""
    direction = "long" if sig["bias"] == "LONG" else "short"
    return strategy.Signal(
        direction=direction,
        bias=sig["bias"],
        session="RTH",
        entry=float(sig["entry"]),
        stop_loss=float(sig["stop_loss"]),
        take_profit1=float(sig["take_profit1"]),
        take_profit2=float(sig["take_profit2"]),
        atr=float(sig.get("atr", 0.0)),
        reason=sig.get("signal", "es_signal"),
        risk_distance=abs(float(sig["entry"]) - float(sig["stop_loss"])),
        timestamp=now,
        max_duration_min=max_duration_min,
        meta={
            "strategy": "ES",
            "rsi": sig.get("rsi"),
            "vol_ratio": sig.get("vol_ratio"),
            "max_duration_min": max_duration_min,
        },
    )


def _risk_for(ms) -> RiskManager:
    """Enveloppe risque isolée par marché — ES (state.risk_es) et EUR/USD
    (state.risk_eur) ont chacun la leur, XAU/USD utilise state.risk."""
    if ms.symbol == "ES":
        return state.risk_es
    if ms.symbol == "EURUSD":
        return state.risk_eur
    return state.risk


def current_equity() -> float:
    eq = state.risk.capital + state.risk_es.capital + state.risk_eur.capital
    for ms in state.market_states.values():
        if ms.position is not None:
            try:
                eq += ms.position.unrealised_pnl(ms.broker.get_price(), ms.broker.contract_size)
            except Exception:
                pass
    return eq


# --------------------------------------------------------------------------- #
# Boucle d'apprentissage autonome — helpers
# --------------------------------------------------------------------------- #
def _launch_auto_pretrain(label: str = "auto", window_months: int = 3, reset: bool = True) -> None:
    """Lance un pretrain en arrière-plan sur les `window_months` derniers mois."""
    if _pretrain_module.get_progress()["running"]:
        logger.info("[AutoPretrain:%s] pretrain déjà en cours — ignoré", label)
        return
    end_d   = date.today().isoformat()
    start_d = (date.today() - timedelta(days=window_months * 30)).isoformat()
    capital = state.risk.capital

    def _done():
        state.push_alert("info", f"[AutoApprenant] Pretrain '{label}' terminé")

    _pretrain_module.launch_pretrain(
        start_d, end_d, symbol="XAUUSD", reset=reset,
        capital=capital, on_complete=_done,
    )
    logger.info("[AutoPretrain:%s] lancé %s → %s", label, start_d, end_d)



# --------------------------------------------------------------------------- #
# Trading loop (one decision per tick)
# --------------------------------------------------------------------------- #
def trading_tick() -> Dict[str, Any]:
    # Ne jamais évaluer de signal live pendant qu'un pretrain/walk-forward/Optuna —
    # lancé manuellement depuis le panel OU automatiquement par wf_monitor (surveillance
    # hebdomadaire, voir wf_monitor.py::maybe_run) — mute temporairement les paramètres
    # du module strategy/strategy_ict via setattr (voir pretrain.py::_STRATEGY_OVERRIDE_LOCK).
    # Ces deux boucles tournent dans des threads différents sur le même process ; sans ce
    # verrou, un trade réel (paper ou live) peut s'ouvrir/se gérer avec des seuils de TEST
    # au lieu des seuils live pendant la fenêtre de mutation. Non-bloquant : on saute ce
    # tick (~2s de boucle), sans impact sur le trading M5.
    if not _pretrain_module._STRATEGY_OVERRIDE_LOCK.acquire(blocking=False):
        return _public_state()
    try:
        return _trading_tick_locked()
    finally:
        _pretrain_module._STRATEGY_OVERRIDE_LOCK.release()


def _trading_tick_locked() -> Dict[str, Any]:
    with state.lock:
        # Daily rollover
        today = db.today_utc()
        daily = db.get_or_create_daily(today, state.risk.capital)
        if state.risk.start_equity_today is None or today != state._current_day:
            # Premier démarrage OU changement de jour → réhydrater depuis la DB
            state._hydrate_today()

        now = datetime.now(timezone.utc)
        session = active_session(now)
        news_status = state.news.status(now)
        session_filter = state.settings.get("session_filter", True)

        state.pattern_weights = db.get_pattern_stats()
        any_active = False
        for ms in state.market_states.values():
            try:
                m5, m15, h1, h4 = build_context(ms.broker)
                sym_strategy = ms.config.get("default_strategy", "A")
                _inst_bad_hours = set(ms.inst_settings.get("bad_hours_cet", []))
                _inst_bot_enabled = ms.inst_settings.get("bot_enabled", True)
                _inst_max_trades = ms.inst_settings.get("max_trades_per_day", _risk_for(ms).max_trades_per_day)
                snap = snapshot(m5, m15, h1, atr_min_override=ms.config["atr_min"],
                               pattern_weights=state.pattern_weights,
                               adaptive_thresholds=ms.adaptive)
                # Longueur réelle du contexte : c'est elle qui conditionne la fiabilité
                # de l'EMA200/EMA50 H1, donc du biais. Exposée pour que la dégradation
                # soit visible au lieu d'être silencieuse (le bot n'est jamais bloqué
                # dessus — cf. H1_BARS_MIN_RELIABLE).
                snap["context_bars"] = {"m5": len(m5), "m15": len(m15),
                                        "h1": len(h1), "h4": len(h4)}
                snap["h1_context_ok"] = len(h1) >= H1_BARS_MIN_RELIABLE
                ms.last_snapshot = snap
                # Alerte propre au biais EMA200 H1 de la stratégie A : sans objet pour
                # la C (qui ne lit pas cette EMA), elle laissait croire à un défaut.
                if (sym_strategy != "C" and len(h1) < H1_BARS_MIN_RELIABLE
                        and not _h1_short_warned.get(ms.symbol)):
                    _h1_short_warned[ms.symbol] = True
                    state.push_alert("warn", f"[{ms.symbol}] Contexte H1 court "
                                             f"({len(h1)} bougies < {H1_BARS_MIN_RELIABLE}) — "
                                             f"biais EMA200 H1 peu fiable")
                elif len(h1) >= H1_BARS_MIN_RELIABLE:
                    _h1_short_warned[ms.symbol] = False

                # Pour les marchés Strategy B, calculer les conditions ICT en temps réel
                if ms.config.get("default_strategy", "A") == "B":
                    try:
                        from strategy_ict import (_h1_bias, _find_order_blocks,
                                                   _in_ob, ADX_MIN_H1, _h1_sr_levels,
                                                   SR_ZONE_ATR_H1, RSI_LONG_MIN, RSI_SHORT_MAX,
                                                   RSI_M15_LONG_MIN, RSI_M15_SHORT_MAX)
                        _bias_ict  = _h1_bias(h1)
                        # Jauges RSI M5/M15 du panel "Statut bot" : snapshot() (Strat A) renvoie
                        # par défaut les seuils XAU (RSI_M5_LONG_MIN/RSI_LOW, ajustés par le
                        # LiveAdaptiveAgent XAUUSD) — sans ce correctif, l'onglet EUR/USD affiche
                        # une zone active qui n'a rien à voir avec le vrai filtre de la Strat B.
                        # RSI M5 : le frontend résout déjà zoneLow/zoneHigh selon h1_bias, on
                        # lui passe juste les bons seuils bruts (long_min/short_max).
                        # RSI M15 : filtre à sens unique (>=45 en LONG, <=55 en SHORT) — pas de
                        # résolution par biais côté frontend pour cette jauge, donc on calcule
                        # directement la zone effective ici selon la direction courante.
                        if isinstance(snap.get("conditions"), dict):
                            snap["conditions"]["rsi_m5_long_min"] = RSI_LONG_MIN
                            snap["conditions"]["rsi_m5_short_max"] = RSI_SHORT_MAX
                            if _bias_ict == "LONG":
                                snap["conditions"]["rsi_m15_low"] = RSI_M15_LONG_MIN
                                snap["conditions"]["rsi_m15_high"] = 100
                            elif _bias_ict == "SHORT":
                                snap["conditions"]["rsi_m15_low"] = 0
                                snap["conditions"]["rsi_m15_high"] = RSI_M15_SHORT_MAX
                            else:
                                snap["conditions"]["rsi_m15_low"] = 0
                                snap["conditions"]["rsi_m15_high"] = 100
                        _atr_ict   = float(m5.iloc[-1].get("atr", 0) or 0)
                        _dir_ict   = _bias_ict or "LONG"
                        _obs_long  = _find_order_blocks(m5, "LONG",  _atr_ict)
                        _obs_short = _find_order_blocks(m5, "SHORT", _atr_ict)
                        _obs_dir   = _obs_long if _bias_ict == "LONG" else _obs_short
                        _cur_ict   = m5.iloc[-1]
                        _in_ob_now = any(_in_ob(float(_cur_ict["low"]), float(_cur_ict["high"]), ob) for ob in _obs_dir)
                        _adx_h1    = float(h1.iloc[-1].get("adx", 0) or 0) if len(h1) > 0 else 0.0
                        _adx_ok    = _adx_h1 >= ADX_MIN_H1
                        _h1_sr     = _h1_sr_levels(h1)
                        _price_ict = float(_cur_ict["close"])
                        _h1_atr    = float(h1.iloc[-1].get("atr", _atr_ict) or _atr_ict) if len(h1) > 0 else _atr_ict
                        _zone_tol  = SR_ZONE_ATR_H1 * _h1_atr
                        _near_res  = any(0 < (r - _price_ict) < _zone_tol for r in _h1_sr["resistance"])
                        _near_sup  = any(0 < (_price_ict - s) < _zone_tol for s in _h1_sr["support"])
                        _sr_active = _near_res or _near_sup

                        _blocking = None
                        if _bias_ict is None:
                            _blocking = "bias_neutre"
                        elif not _adx_ok and not _sr_active:
                            _blocking = "adx_h1_trop_bas"
                        elif not _obs_dir and not _sr_active:
                            _blocking = "aucun_ob_detecte"
                        elif not _in_ob_now and not _sr_active:
                            _blocking = "prix_hors_ob"

                        snap["ict_conditions"] = {
                            "h1_bias":        _bias_ict or "NEUTRE",
                            "adx_h1":         round(_adx_h1, 1),
                            "adx_ok":         _adx_ok,
                            "ob_count_long":  len(_obs_long),
                            "ob_count_short": len(_obs_short),
                            "in_ob_zone":     _in_ob_now,
                            "sr_active":      _sr_active,
                            "sr_zone":        "resistance" if _near_res else ("support" if _near_sup else None),
                            "blocking_reason": _blocking,
                            "obs": [{"type": "bullish" if _dir_ict == "LONG" else "bearish",
                                     "low": round(ob["low"], 5), "high": round(ob["high"], 5)}
                                    for ob in _obs_dir[:5]],
                        }
                    except Exception:
                        pass

                # Pour ES, calculer les vraies conditions strategy_es en temps réel —
                # snapshot() (Strat A) ci-dessus n'a aucun rapport avec ES (moteur
                # complètement différent : bias EMA200, EMA9/21, RSI quasi désactivé
                # par défaut, ADX/VWAP désactivés par défaut). Sans ça, le panel
                # "Statut bot" affichait des seuils XAU trompeurs pour ES.
                elif sym_strategy == "ES":
                    try:
                        m5_es, h1_es = build_context_es(ms.broker)
                        _cur_es = m5_es.iloc[-1]
                        _close_es = float(_cur_es["close"])
                        _ema9_es = float(_cur_es.get("ema9", 0) or 0)
                        _ema21_es = float(_cur_es.get("ema21", 0) or 0)
                        _rsi_es = float(_cur_es.get("rsi", 50) or 50)
                        _vwap_es = float(_cur_es.get("vwap", 0) or 0)
                        # _es_settings, pas strategy_es.DEFAULTS : ce panel doit refléter les
                        # mêmes réglages que ceux réellement utilisés par la boucle live
                        # (voir plus bas "elif sym_strategy == 'ES':" côté entrée) — sinon le
                        # panel affiche encore les seuils par défaut même après que
                        # l'utilisateur a changé les vrais réglages en live.
                        with _es_settings_lock:
                            _p_es = dict(_es_settings)
                        _use_h1_es = bool(_p_es.get("h1_filter", 0)) and len(h1_es) > 0
                        _ema200_ref_es = (float(h1_es.iloc[-1].get("ema200", 0) or 0) if _use_h1_es
                                          else float(_cur_es.get("ema200", 0) or 0))
                        _bias_es = None
                        if _ema200_ref_es > 0:
                            _bias_es = "LONG" if _close_es > _ema200_ref_es else "SHORT"
                        _ema_align_es = bool(_bias_es) and (
                            (_bias_es == "LONG" and _ema9_es >= _ema21_es) or
                            (_bias_es == "SHORT" and _ema9_es <= _ema21_es)
                        )
                        _adx_h1_es = float(h1_es.iloc[-1].get("adx", 0) or 0) if len(h1_es) > 0 else 0.0
                        _adx_min_es = float(_p_es.get("adx_min", 0))
                        _adx_ok_es = (_adx_min_es <= 0) or (_adx_h1_es >= _adx_min_es)
                        _vwap_filter_es = bool(_p_es.get("vwap_filter", 0))
                        _vwap_ok_es = (not _vwap_filter_es) or (bool(_bias_es) and (
                            (_bias_es == "LONG" and _close_es >= _vwap_es) or
                            (_bias_es == "SHORT" and _close_es <= _vwap_es)
                        ))
                        _in_rth_es, _et_hour_es = None, None
                        try:
                            import pytz
                            _et_now = now.astimezone(pytz.timezone("America/New_York"))
                            _dec_h_es = _et_now.hour + _et_now.minute / 60.0
                            _open_dec_es = _p_es["session_open_h"] + _p_es["session_open_m"] / 60.0
                            _close_dec_es = _p_es["session_close_h"] + _p_es["session_close_m"] / 60.0
                            _in_rth_es = _open_dec_es <= _dec_h_es < _close_dec_es
                            _et_hour_es = _et_now.hour
                        except Exception:
                            pass

                        _blocking_es = None
                        if _in_rth_es is False:
                            _blocking_es = "hors_rth"
                        elif _bias_es is None:
                            _blocking_es = "bias_indisponible"
                        elif not _ema_align_es:
                            _blocking_es = "ema9_21_non_aligne"
                        elif not _adx_ok_es:
                            _blocking_es = "adx_h1_trop_bas"
                        elif not _vwap_ok_es:
                            _blocking_es = "hors_vwap"

                        snap["es_conditions"] = {
                            "bias":              _bias_es or "NEUTRE",
                            "close":             round(_close_es, 2),
                            "ema9":              round(_ema9_es, 2),
                            "ema21":             round(_ema21_es, 2),
                            "ema200":            round(_ema200_ref_es, 2),
                            "ema_align_ok":      _ema_align_es,
                            "rsi":               round(_rsi_es, 1),
                            "rsi_long_min":      _p_es["rsi_long"],
                            "rsi_short_max":     _p_es["rsi_short"],
                            "adx_h1":            round(_adx_h1_es, 1),
                            "adx_min":           _adx_min_es,
                            "adx_filter_active": _adx_min_es > 0,
                            "adx_ok":            _adx_ok_es,
                            "vwap":              round(_vwap_es, 2),
                            "vwap_filter_active": _vwap_filter_es,
                            "vwap_ok":           _vwap_ok_es,
                            "session_rth":       _in_rth_es,
                            "session_et_hour":   _et_hour_es,
                            "session_open_h":    _p_es.get("session_open_h"),
                            "session_open_m":    _p_es.get("session_open_m"),
                            "session_close_h":   _p_es.get("session_close_h"),
                            "session_close_m":   _p_es.get("session_close_m"),
                            "blocking_reason":   _blocking_es,
                        }
                    except Exception:
                        pass


                def _set_loop_gate(reason: str):
                    """Surcharge blocking_reason dans conditions pour debug dashboard."""
                    c = ms.last_snapshot.get("conditions")
                    if isinstance(c, dict):
                        c["blocking_reason"] = reason  # toujours écraser — la raison réelle prime sur le snapshot
                    # Copie hors de `conditions` : ce dict est celui de la stratégie A
                    # (snapshot() le remplit avec ses propres motifs, ex. « atr_trop_bas »).
                    # Le dashboard de la C ne lit que cette clé, pour ne jamais
                    # afficher un motif de la A comme raison d'attente de la C.
                    ms.last_snapshot["loop_gate"] = reason

                # BOOTSTRAP_MODE : lever les blocages capital/daily-stop uniquement
                # — max_trades_per_day est respecté pour éviter les doublons
                if strategy.BOOTSTRAP_MODE:
                    _risk = _risk_for(ms)
                    if _risk.blocked:
                        _risk.blocked = False
                        _risk.block_reason = ""
                        if ms.symbol == "XAUUSD":
                            db.update_daily(db.today_utc(), {"blocked": 0})
                    if ms.circuit_breaker_until is not None:
                        ms.circuit_breaker_until = None
                        ms.recent_results.clear()

                # Vérifier la fiabilité des données AVANT toute gestion de position.
                # Sur données synthétiques, ni les entrées ni la gestion TP/SL ne doivent
                # s'exécuter — les prix simulés sont aléatoires et fermeraient les positions
                # à des niveaux irréels.
                data_synthetic = hasattr(ms.broker, "is_synthetic") and ms.broker.is_synthetic()
                if data_synthetic:
                    # N'alerter qu'une fois par transition (pas à chaque tick de 5s)
                    if not ms.last_snapshot.get("_was_synthetic"):
                        state.push_alert("warn", f"[{ms.symbol}] Données synthétiques — gestion suspendue (retry dans 15s)")
                    ms.last_snapshot["_was_synthetic"] = True
                    _set_loop_gate("données_synthétiques")
                    if ms.position is not None:
                        any_active = True
                    continue
                # Retour aux données réelles — log une fois
                if ms.last_snapshot.get("_was_synthetic"):
                    state.push_alert("info", f"[{ms.symbol}] Données réelles restaurées")
                    ms.last_snapshot["_was_synthetic"] = False

                # ---- Manage open position ----
                _just_closed = False
                if ms.position is not None:
                    pos = ms.position
                    close_info = ms.broker.update_position(pos)
                    age_min = (now - pos.open_time).total_seconds() / 60.0
                    _max_duration = pos.meta.get("max_duration_min", strategy.MAX_TRADE_MINUTES)
                    if close_info is None and age_min >= _max_duration:
                        close_info = ms.broker.close_position(pos, "timeout")
                    if close_info and close_info.get("closed"):
                        _finalize_trade(ms, pos, close_info, now)
                        ms.position = None
                        ms.last_close_time = now
                        _just_closed = True  # pas de ré-entrée dans la même itération
                    elif close_info and close_info.get("reason") == "tp1_partial":
                        state.push_alert("info", f"[{ms.symbol}] TP1 atteint — {round(strategy.TP1_CLOSE_RATIO * 100)}% clôturé")

                # ---- Look for entry ----
                # ES suit son propre calendrier RTH (9h30-16h ET), sans rapport avec
                # les fenêtres London/NY en heure CET définies par active_session() —
                # strategy_es.evaluate() applique déjà son propre gate de session RTH,
                # donc le gate CET générique ne s'applique pas ici (il bloquerait
                # quasiment tous les trades ES sinon).
                # La C ne connaît pas les sessions : la méthode qu'elle
                # transcrit n'en parle pas, et pretrain la fait tourner sans ce
                # filtre. Le laisser ici ferait diverger le live du backtest —
                # exactement le défaut qui a coûté le biais H1 à ce dépôt.
                can_enter_session = (
                    True if sym_strategy in ("ES", "C")
                    else (session is not None) or (not session_filter)
                )
                # La C est exclue du filtre macro. Il juge un LONG/SHORT sur
                # snap["bias"], qui est le biais EMA H1 de la stratégie A — pas
                # le sens de la C, fixé par le balayage journalier. Mesuré sur
                # la règle : quand les deux donnent un sens, ils ne sont
                # d'accord que 30 % du temps. Appliqué tel quel, il bloquait
                # des SHORT C parce que la A voyait un LONG, et laissait passer
                # l'inverse ; et pretrain mode C ne l'applique pas, donc le
                # live aurait divergé du backtest comme pour la session.
                if sym_strategy == "C":
                    macro_blocked, macro_reason = False, ""
                else:
                    macro_blocked, macro_reason = state.macro.blocks_entry(ms.symbol, snap.get("bias", "NEUTRE"))
                if macro_blocked:
                    state.push_alert("warn", f"[{ms.symbol}] Macro bloqué: {macro_reason}")
                # Circuit breaker — lever la pause si le délai est écoulé
                if ms.circuit_breaker_until is not None and now >= ms.circuit_breaker_until:
                    ms.circuit_breaker_until = None
                    ms.recent_results.clear()
                    state.push_alert("info", f"[{ms.symbol}] Circuit breaker levé — reprise du trading")

                # Calculer la raison de blocage boucle externe (indépendant de evaluate())
                if ms.position is None:
                    if not can_enter_session:
                        _set_loop_gate("hors_session")
                    elif _risk_for(ms).blocked:
                        _set_loop_gate(f"risk: {_risk_for(ms).block_reason}")
                    elif news_status["blocked"]:
                        _set_loop_gate("actualités")
                    elif macro_blocked:
                        _set_loop_gate(f"macro: {macro_reason}")
                    elif ms.circuit_breaker_until is not None:
                        _set_loop_gate("circuit_breaker")
                    elif ms.daily_stopped:
                        _set_loop_gate("stop_journalier")
                    elif not _inst_bot_enabled:
                        _set_loop_gate("bot_désactivé")
                    elif ms.trades_today >= _inst_max_trades:
                        _set_loop_gate(f"max_trades: {ms.trades_today}/{_inst_max_trades}")

                # Cooldown 300s (1 bougie M5) après fermeture — évite la ré-entrée sur le même signal
                _CLOSE_COOLDOWN_SECS = 300
                _in_cooldown = (
                    ms.last_close_time is not None
                    and (now - ms.last_close_time).total_seconds() < _CLOSE_COOLDOWN_SECS
                )
                _bs = strategy.BOOTSTRAP_MODE
                _daily_limit_ok = ms.trades_today < _inst_max_trades
                if (ms.position is None and not _just_closed and not _in_cooldown
                        and _daily_limit_ok and can_enter_session
                        and not ms.daily_stopped
                        and (_bs or (
                            not _risk_for(ms).blocked
                            and not news_status["blocked"]
                            and not macro_blocked
                            and ms.circuit_breaker_until is None
                            and _inst_bot_enabled
                        ))):
                    if sym_strategy == "C":
                        from strategy_sweep import (evaluate_sweep as _eval_sweep,
                                                    resample as _rs_sweep)
                        # Les frames sont REFABRIQUÉES ici au lieu de réutiliser
                        # m15/h1 : build_context() agrège en label="right" alors
                        # que pretrain (et strategy_sweep.resample) agrègent en
                        # label="left". Réutiliser les frames du contexte ferait
                        # lire à _closed() des bornes décalées d'une bougie, donc
                        # un live qui ne calcule pas la même chose que le
                        # backtest, sans la moindre erreur visible.
                        _rlogc: Dict[str, Any] = {}
                        sig = _eval_sweep(m5, _rs_sweep(m5, "15min"),
                                          _rs_sweep(m5, "60min"), _rs_sweep(m5, "1D"),
                                          now=now, _reject_log=_rlogc)
                        if sig is None and _rlogc:
                            ms.last_snapshot["reject_log"] = _rlogc
                            _set_loop_gate("evaluate_sweep: " + list(_rlogc.keys())[0])
                    elif sym_strategy == "B":
                        from strategy_ict import evaluate_ict as _eval_ict
                        sig = _eval_ict(m5, m15, h1, now=now,
                                        check_session=session_filter,
                                        atr_min=ms.config["atr_min"],
                                        bad_hours=_inst_bad_hours)
                    elif sym_strategy == "ES":
                        m5_es, h1_es = build_context_es(ms.broker)
                        # _es_settings : mêmes réglages qu'utilisés par /api/es/pretrain — avant ce
                        # changement, le live tournait toujours sur strategy_es.DEFAULTS bruts, donc
                        # éditer ce panel (ex. heures bloquées ET) n'avait aucun effet en live.
                        with _es_settings_lock:
                            _es_params = dict(_es_settings)
                        _es_sig = strategy_es.evaluate(m5_es, params=_es_params, ts=now, h1=h1_es)
                        sig = (_es_signal_to_dataclass(_es_sig, now, ms.config.get("max_duration_min", 45))
                               if _es_sig is not None else None)
                        if sig is None:
                            _set_loop_gate("evaluate_es: no_signal")
                    else:
                        _rlog: Dict[str, Any] = {}
                        sig = evaluate(m5, m15, h1, h4=h4, now=now, check_session=session_filter,
                                       atr_min=ms.config["atr_min"],
                                       pattern_weights=state.pattern_weights,
                                       adaptive_thresholds=ms.adaptive,
                                       _reject_log=_rlog,
                                       bad_hours=_inst_bad_hours)
                        if sig is None and _rlog:
                            ms.last_snapshot["reject_log"] = _rlog
                            _set_loop_gate("evaluate: " + list(_rlog.keys())[0])
                            logger.info("[%s] evaluate() rejet: %s", ms.symbol, _rlog)
                    if sig is not None:
                        ms.last_signal = sig.to_dict()
                        _mkt_risk = _risk_for(ms)
                        decision = _mkt_risk.can_open_trade(
                            sig.entry, sig.stop_loss,
                            contract_size=ms.config["contract_size"],
                        )
                        # ES : lots génériques (pas de 0.01) — taille en contrats entiers,
                        # même formule que pretrain_es.py::run_pretrain_es (walk-forward validé),
                        # contre le capital ES isolé (_mkt_risk = state.risk_es).
                        # can_open_trade() ci-dessus reste la porte (blocked / max-trades /
                        # daily-stop) ; seul le volume est recalculé.
                        if decision.allowed and sym_strategy == "ES":
                            sl_ticks = max(1, round(abs(sig.entry - sig.stop_loss) / strategy_es.TICK_SIZE))
                            contracts = strategy_es.size_contracts(
                                _mkt_risk.capital, _mkt_risk._effective_risk_pct(), sl_ticks)
                            decision = RiskDecision(
                                True, "ok", volume=float(contracts),
                                risk_amount=sl_ticks * strategy_es.TICK_VALUE * contracts,
                                stop_distance=abs(sig.entry - sig.stop_loss),
                            )
                        # BOOTSTRAP_MODE : si bloqué uniquement par taille de lot / capital,
                        # forcer lot minimum 0.01 pour collecter les données ML.
                        # NE PAS contourner max_trades_per_day ni daily_stop (évite les 10× même trade).
                        if not decision.allowed and strategy.BOOTSTRAP_MODE and sym_strategy != "ES":
                            sl_dist = abs(sig.entry - sig.stop_loss)
                            if (sl_dist > 0
                                    and ms.trades_today < _inst_max_trades
                                    and not state.risk.blocked):
                                risk_amt = 0.01 * sl_dist * ms.config["contract_size"]
                                decision = RiskDecision(True, "bootstrap_min_lot",
                                                        volume=0.01, risk_amount=risk_amt,
                                                        stop_distance=sl_dist)
                        if decision.allowed:
                            # TP1 doit être rentable après coûts aller+retour (spread + 2×slippage)
                            _roundtrip = ms.broker.spread + 2 * ms.broker.slippage
                            _tp1_viable = (
                                (sig.direction == "long"  and sig.take_profit1 > sig.entry + _roundtrip) or
                                (sig.direction == "short" and sig.take_profit1 < sig.entry - _roundtrip)
                            )
                            if _tp1_viable:
                                _open_trade(ms, sig, decision, now)
                            else:
                                _set_loop_gate("tp1_below_fill: risque trop faible vs spread")
                        else:
                            _set_loop_gate(f"risk_trade: {decision.reason}")
                            state.push_alert("warn", f"[{ms.symbol}] Signal ignoré: {decision.reason}")

                if ms.position is not None:
                    any_active = True
            except Exception:
                traceback.print_exc()

        # ---- Determine overall bot status ----
        # Le motif accompagne le statut : un « BLOQUE » sans explication se lit
        # comme une panne (constaté le 30/11/2026).
        if state.risk.blocked:
            state.bot_status = "BLOQUE"
            state.bot_status_reason = f"risque : {state.risk.block_reason or 'stop journalier'}"
        elif news_status["blocked"]:
            state.bot_status = "BLOQUE"
            _ev = news_status.get("next_event")
            _ev = _ev.get("title") if isinstance(_ev, dict) else None
            state.bot_status_reason = ("annonce économique" + (f" : {_ev}" if _ev else "")
                                       + " — reprise automatique après")
        elif session is None and session_filter:
            state.bot_status = "EN VEILLE"
            state.bot_status_reason = "hors session Londres/New York (l'or en stratégie C n'est pas concerné)"
        else:
            state.bot_status = "ACTIF"
            state.bot_status_reason = ""

        # researcher / adaptive désactivés (voir CLAUDE.md) — plus d'appel périodique ici
        # Walk-forward automatique (surveillance) : lance un thread qui APPELLE
        # pretrain.run_walk_forward() et mute donc temporairement strategy.* comme tout
        # walk-forward — protégé par _STRATEGY_OVERRIDE_LOCK (voir trading_tick() ci-dessus),
        # pas par une isolation propre à wf_monitor. Le nom "diagnostic seul" fait référence
        # au fait qu'il ne modifie jamais les réglages LIVE persistés, pas à une absence de
        # setattr temporaire sur le module partagé.
        # DÉSACTIVÉ le 30/11/2026 : run_walk_forward() est appelé ici sans
        # strategy_mode, donc il rejouait la stratégie A (plus tradée) toutes les
        # semaines et poussait une alerte « hors critères » sur une stratégie que
        # le bot n'utilise plus. Le test de la C se lance à la main depuis le
        # tableau de bord (« Tester la stratégie C »).
        # state.wf_monitor.maybe_run(has_active_position=any_active)

        return _public_state(session, news_status)


def _open_trade(ms: MarketState, sig, decision, now):
    pos = ms.broker.market_order(
        sig.direction, decision.volume, sig.stop_loss,
        sig.take_profit1, sig.take_profit2,
        session=sig.session, meta=sig.meta, risk_amount=decision.risk_amount,
    )
    ms.position = pos
    _risk_for(ms).register_open()
    ms.trades_today += 1

    trade_id = db.insert_trade({
        "symbol": ms.symbol,
        "direction": sig.direction,
        "session": sig.session,
        "entry_time": pos.open_time.isoformat(),
        "entry_price": pos.entry,
        "stop_loss": sig.stop_loss,
        "take_profit1": sig.take_profit1,
        "take_profit2": sig.take_profit2,
        "volume": decision.volume,
        "risk_amount": decision.risk_amount,
        "status": "open",
        "mode": state.settings.get("mode", "paper"),
        "meta": {"ticket": pos.ticket, "reason": sig.reason, **sig.meta},
    })
    # Persist trade_id back into meta in DB so recovery after restart works
    db.update_trade(trade_id, {"meta": json.dumps({
        "ticket": pos.ticket, "reason": sig.reason,
        "trade_id": trade_id, **sig.meta,
    })})
    pos.meta["trade_id"] = trade_id

    # Logging ML — stratégie B uniquement
    if sig.meta.get("strategy") == "ICT_B":
        sess_start_h = {"London": 7, "NY": 13}.get(sig.session, 7)
        session_hour = (ts.hour + ts.minute / 60.0) - sess_start_h
        _feat_log.log_entry(trade_id, sig.meta,
                            ts_utc=pos.open_time.isoformat(),
                            session=sig.session,
                            session_hour=round(session_hour, 2))
    if ms.symbol == "XAUUSD":  # daily_stats est la table XAU (state.risk) — ES/EUR n'y écrivent pas
        db.update_daily(db.today_utc(), {"trade_count": state.risk.trades_today})
    arrow = "🟢 LONG" if sig.direction == "long" else "🔴 SHORT"
    msg = (f"{arrow} <b>{ms.config['name']} ouvert</b>\n"
           f"Entrée : {pos.entry:.5f}\n"
           f"SL : {sig.stop_loss:.5f}  TP1 : {sig.take_profit1:.5f}  TP2 : {sig.take_profit2:.5f}\n"
           f"Raison : {sig.reason}\nSession : {sig.session}")
    state.push_alert("entry", f"[{ms.symbol}] {arrow} ouvert @ {pos.entry:.5f} ({sig.reason})")
    threading.Thread(target=_send_telegram, args=(msg,), daemon=True).start()


def _finalize_trade(ms: MarketState, pos: Position, close_info: Dict[str, Any], now: datetime):
    pnl = float(close_info["pnl"])
    _mkt_risk = _risk_for(ms)
    _mkt_risk.register_close(pnl)

    # Per-instrument P&L tracking and daily stop
    ms.pnl_today += pnl
    _inst_stop_pct = ms.inst_settings.get("daily_stop_pct", 2.0)
    _start_eq = _mkt_risk.start_equity_today or _mkt_risk.capital
    if not ms.daily_stopped and _start_eq > 0 and ms.pnl_today <= -abs(_start_eq * _inst_stop_pct / 100.0):
        ms.daily_stopped = True
        state.push_alert("warn", f"[{ms.symbol}] Stop journalier atteint ({ms.pnl_today:+.2f}$)")

    # Update pattern performance stats
    triggers = pos.meta.get("triggers", [])
    won = pnl > 0

    # Agent live adaptatif XAUUSD — apprend de chaque trade réel
    if ms.symbol == "XAUUSD":
        try:
            state.live_agent.on_trade_closed(won=won, pnl=pnl,
                                             features=pos.meta.get("ml_features"))
            # Transition BOOTSTRAP → filtres calibrés : lancer pretrain automatique
            if state.live_agent.consume_bootstrap_exit():
                from live_agent import BOOTSTRAP_EXIT_TRADES
                state.push_alert("info",
                    f"[AutoApprenant] {BOOTSTRAP_EXIT_TRADES} trades live — BOOTSTRAP désactivé, pretrain lancé")
                _launch_auto_pretrain(label="post_bootstrap", window_months=3)
        except Exception:
            pass

    # Circuit breaker — WR glissant sur les 15 derniers trades
    ms.recent_results.append(won)
    if len(ms.recent_results) > 15:
        ms.recent_results = ms.recent_results[-15:]
    if len(ms.recent_results) >= 10:
        rolling_wr = sum(ms.recent_results) / len(ms.recent_results)
        if rolling_wr < 0.38 and ms.circuit_breaker_until is None:
            ms.circuit_breaker_until = now + timedelta(hours=2)
            state.push_alert("warn", f"[{ms.symbol}] Circuit breaker: WR {rolling_wr:.0%} sur {len(ms.recent_results)} trades → pause 2h")

    if triggers:
        db.update_pattern_stats(triggers, won)
        state.pattern_weights = db.get_pattern_stats()

    # Update adaptive thresholds with entry context features
    ml_features = pos.meta.get("ml_features")
    if ml_features:
        try:
            ms.adaptive.update(ml_features, pos.entry, won)
        except Exception:
            pass

    duration = (now - pos.open_time).total_seconds() / 60.0
    trade_id = pos.meta.get("trade_id")

    # Logging ML — stratégie B uniquement
    if trade_id and pos.meta.get("strategy") == "ICT_B":
        risk_amount = pos.meta.get("risk_amount") or abs(pos.entry - pos.stop_loss) * pos.volume * 100.0
        _feat_log.log_exit(trade_id, pnl=pnl, risk_amount=risk_amount,
                           exit_reason=close_info.get("reason", ""),
                           duration_min=duration)
    start_eq = _mkt_risk.start_equity_today or _mkt_risk.capital
    _exit_patch = {
        "exit_time": now.isoformat(),
        "exit_price": close_info["exit_price"],
        "pnl": round(pnl, 2),
        "pnl_pct": round(pnl / start_eq * 100.0, 3),
        "duration_min": round(duration, 1),
        "status": "closed",
        "exit_reason": close_info["reason"],
    }
    if trade_id:
        _updated = db.update_trade(trade_id, _exit_patch)
        if not _updated:
            # La ligne a été supprimée par un Reset pendant que le trade était ouvert.
            # On ré-insère une ligne complète pour que l'historique reste cohérent.
            db.insert_trade({
                "symbol": ms.symbol,
                "direction": pos.direction,
                "session": pos.meta.get("session", ""),
                "entry_time": pos.open_time.isoformat(),
                "exit_time": now.isoformat(),
                "entry_price": pos.entry,
                "exit_price": close_info["exit_price"],
                "stop_loss": pos.stop_loss,
                "take_profit1": pos.take_profit1,
                "take_profit2": pos.take_profit2,
                "volume": pos.volume,
                "risk_amount": pos.meta.get("risk_amount"),
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl / start_eq * 100.0, 3),
                "duration_min": round(duration, 1),
                "status": "closed",
                "exit_reason": close_info["reason"],
                "mode": state.settings.get("mode", "paper"),
                "meta": pos.meta,
            })
    if ms.symbol == "XAUUSD":  # daily_stats/equity_points = table XAU (state.risk) uniquement
        today = db.today_utc()
        daily = db.get_daily(today) or {"pnl": 0.0}
        db.update_daily(today, {
            "pnl": round((daily.get("pnl") or 0.0) + pnl, 2),
            "blocked": 1 if state.risk.blocked else 0,
        })
        db.add_equity_point(state.risk.capital, source="live")

    # Record trade context for agent learning
    if trade_id:
        try:
            agent_memory.record_trade_context(trade_id, {
                "adx":     ms.last_snapshot.get("adx"),
                "atr":     ms.last_snapshot.get("atr_m5"),
                "atr_avg": ms.last_snapshot.get("atr_avg"),
                "rsi_m5":  ms.last_snapshot.get("rsi_m5"),
                "rsi_m15": ms.last_snapshot.get("rsi_m15"),
                "session": ms.last_snapshot.get("session"),
                "bias":    ms.last_signal.get("direction") if isinstance(ms.last_signal, dict) else ms.last_signal,
                "won":     pnl > 0,
            })
        except Exception:
            pass

    result = "✅ GAGNANT" if pnl >= 0 else "❌ PERDANT"
    state.push_alert("exit", f"[{ms.symbol}] {result} {pnl:+.2f}$ ({close_info['reason']})")
    msg = (f"{result} <b>{ms.config['name']} clôturé</b>\n"
           f"PnL : {pnl:+.2f}$  Durée : {round(duration, 1)} min\n"
           f"Raison : {close_info['reason']}")
    threading.Thread(target=_send_telegram, args=(msg,), daemon=True).start()
    if _mkt_risk.blocked:
        state.push_alert("danger", "🛑 Stop journalier atteint — bot bloqué jusqu'à demain")
        threading.Thread(target=_send_telegram,
                         args=("🛑 <b>Stop journalier atteint</b> — bot bloqué jusqu'à demain",),
                         daemon=True).start()


# --------------------------------------------------------------------------- #
# Public state serialisation
# --------------------------------------------------------------------------- #
def _position_payload(ms: MarketState) -> Optional[Dict[str, Any]]:
    pos = ms.position
    if pos is None:
        return None
    try:
        price = ms.broker.get_price()
    except Exception:
        price = pos.entry
    upnl = pos.unrealised_pnl(price, ms.broker.contract_size)
    age = (datetime.now(timezone.utc) - pos.open_time).total_seconds()
    # Même source que le timeout réel appliqué dans la boucle de trading : ES stocke
    # son propre max_duration_min (45) dans pos.meta, alors que strategy.MAX_TRADE_MINUTES
    # vaut 75 — lire le global ici affichait 30 minutes de trop sur les positions ES.
    _cap_min = pos.meta.get("max_duration_min", strategy.MAX_TRADE_MINUTES)
    remaining_sec = max(0, int(_cap_min) * 60 - int(age))

    if pos.direction == "long":
        denom1 = (pos.take_profit1 - pos.entry) or 1e-9
        denom2 = (pos.take_profit2 - pos.entry) or 1e-9
        prog1 = (price - pos.entry) / denom1
        prog2 = (price - pos.entry) / denom2
    else:
        denom1 = (pos.entry - pos.take_profit1) or 1e-9
        denom2 = (pos.entry - pos.take_profit2) or 1e-9
        prog1 = (pos.entry - price) / denom1
        prog2 = (pos.entry - price) / denom2

    return {
        "ticket": pos.ticket,
        "direction": pos.direction,
        "entry": round(pos.entry, 5),
        "price": round(price, 5),
        "stop_loss": round(pos.stop_loss, 5),
        "take_profit1": round(pos.take_profit1, 5),
        "take_profit2": round(pos.take_profit2, 5),
        "volume": pos.volume,
        "remaining": pos.remaining,
        "tp1_done": pos.tp1_done,
        "session": pos.session,
        "unrealised_pnl": round(upnl, 2),
        "open_time": pos.open_time.isoformat(),
        "age_seconds": int(age),
        "remaining_seconds": remaining_sec,
        "max_duration_min": int(_cap_min),
        "progress_tp1": 1.0 if pos.tp1_done else round(max(-1.0, min(prog1, 1.5)), 3),
        "progress_tp2": round(max(-1.0, min(prog2, 1.5)), 3),
        "risk_amount": round(pos.risk_amount, 2),
    }


def _public_state(session=None, news_status=None) -> Dict[str, Any]:
    if news_status is None:
        news_status = state.news.status()
    if "time_blocked" not in news_status:
        news_status = dict(news_status)
        news_status["time_blocked"] = state.news.blocked_time_summary(session_fn=active_session)
    today = db.today_utc()
    daily = db.get_daily(today) or {"pnl": 0.0, "start_equity": state.risk.capital}
    day_pnl = daily.get("pnl") or 0.0
    start_eq = daily.get("start_equity") or state.risk.capital

    _sym_to_td = {"XAUUSD": "XAU/USD", "EURUSD": "EUR/USD"}
    markets = {}
    for sym, ms in state.market_states.items():
        snap = ms.last_snapshot
        # Préférer le prix du feed WebSocket temps réel au close OHLCV (stale jusqu'à 5 min)
        rt_tick = realtime_feed.get_latest(_sym_to_td.get(sym, sym))
        live_price = rt_tick["price"] if rt_tick else snap.get("price")
        markets[sym] = {
            "symbol": sym,
            "name": ms.config["name"],
            # Stratégie réellement branchée sur ce marché en live (A, B, C, ES).
            "strategy": ms.config.get("default_strategy", "A"),
            # Dernier motif qui a empêché une entrée, posé par la boucle de trading.
            "loop_gate": snap.get("loop_gate"),
            # "bias" générique (snap["bias"], Strat A : close vs EMA50) peut diverger du
            # biais réellement utilisé pour gater les trades Strat B (EMA50 vs EMA200,
            # snap["ict_conditions"]["h1_bias"]) ou ES (snap["es_conditions"]["bias"]) —
            # toujours préférer le biais spécifique à la stratégie active quand il existe.
            "bias": (snap.get("ict_conditions") or {}).get("h1_bias")
                    or (snap.get("es_conditions") or {}).get("bias")
                    or snap.get("bias", "NEUTRE"),
            "session": snap.get("session", "Hors session"),
            "price": live_price,
            "indicators": {
                "rsi_m5": snap.get("rsi_m5"),
                "rsi_m15": snap.get("rsi_m15"),
                "atr_m5": snap.get("atr_m5"),
                "atr_avg": snap.get("atr_avg"),
                "atr_min": ms.config["atr_min"],
            },
            "position": _position_payload(ms),
            "last_signal": ms.last_signal,
            "conditions": snap.get("conditions"),
            "ict_conditions": snap.get("ict_conditions"),
            "es_conditions": snap.get("es_conditions"),
            "reject_log": snap.get("reject_log"),
            # Longueur du contexte multi-TF : c'est elle qui conditionne la fiabilité
            # de l'EMA200/EMA50 H1, donc du biais. Ce payload est une liste blanche —
            # une clé ajoutée au snapshot et pas recopiée ici n'atteint jamais le
            # dashboard (le panneau restait vide sans la moindre erreur).
            "context_bars": snap.get("context_bars"),
            "h1_context_ok": snap.get("h1_context_ok"),
            # Risque isolé par marché (ES a sa propre enveloppe — voir _risk_for()).
            # Pour XAU/EUR c'est le même objet que le "risk" global ci-dessous.
            "risk": _risk_for(ms).status(),
            "ml_gate": {},
            "data_provider": getattr(getattr(ms.broker, "data", None), "provider", None),
            "data_errors": {k: v for k, v in __import__("data_provider").get_last_errors().items()
                            if k.startswith(sym + ":")},
            "trades_today": ms.trades_today,
            "pnl_today": round(ms.pnl_today, 2),
            "daily_stopped": ms.daily_stopped,
            "inst_settings": ms.inst_settings,
        }

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "bot_status": state.bot_status,
        "bot_status_reason": state.bot_status_reason,
        "mode": state.settings.get("mode", "paper"),
        "day_pnl": round(day_pnl, 2),
        "day_pnl_pct": round(day_pnl / start_eq * 100.0, 3) if start_eq else 0.0,
        "trades_today": state.risk.trades_today,
        "max_trades_per_day": state.risk.max_trades_per_day,
        "risk": state.risk.status(),
        "news": news_status,
        "macro": state.macro.status(),
        "live_agent": state.live_agent.status(),
        "wf_monitor": state.wf_monitor.status(),
        "researcher": None,
        "adaptive": None,
        "alerts": state.alerts[-8:],
        "telegram": _telegram_configured(),
        "settings": {
            "session_filter": state.settings.get("session_filter", True),
            "active_markets": state.settings.get("active_markets", ["XAUUSD"]),
        },
        "markets": markets,
        "realtime": {
            "connected": realtime_feed.is_connected(),
            "xauusd_tick": realtime_feed.get_latest("XAU/USD"),
            "eurusd_tick": realtime_feed.get_latest("EUR/USD"),
        },
    }


# --------------------------------------------------------------------------- #
# Background loop
# --------------------------------------------------------------------------- #
@app.on_event("startup")
async def _startup():
    # Restaurer les heures bloquées depuis les settings persistés
    saved_hours = state.settings.get("bad_hours_cet")
    if saved_hours is not None:
        strategy.BAD_HOURS_CET = set(saved_hours)
    try:
        realtime_feed.start_feed()
    except Exception:
        traceback.print_exc()
    asyncio.create_task(_loop())
    asyncio.create_task(_price_tick())
    asyncio.create_task(_learning_loop())


async def _price_tick():
    """Boucle légère toutes les secondes : met à jour le prix temps réel depuis le feed
    WebSocket Twelve Data (non-bloquant) et vérifie TP/SL sur les positions ouvertes."""
    _sym_to_td = {"XAUUSD": "XAU/USD", "EURUSD": "EUR/USD"}
    while True:
        await asyncio.sleep(1)
        try:
            with state.lock:
                for sym, ms in state.market_states.items():
                    # Lire le prix depuis le feed WebSocket — opération non-bloquante
                    tick = realtime_feed.get_latest(_sym_to_td.get(sym, sym))
                    if tick is None:
                        continue
                    rt_price = tick["price"]
                    # Mettre à jour le prix pour tous les symboles (avec ou sans position)
                    ms.last_snapshot["price"] = rt_price

                    pos = ms.position
                    if pos is None:
                        continue
                    # Vérifier TP/SL avec le prix temps réel
                    direction = pos.direction
                    if direction == "long":
                        if rt_price <= pos.stop_loss:
                            _sl_reason = "sl_realtime" if not pos.tp1_done else "sl_after_tp1"
                            close_info = ms.broker.close_position(pos, _sl_reason, price=pos.stop_loss)
                            if close_info and close_info.get("closed"):
                                now = datetime.now(timezone.utc)
                                _finalize_trade(ms, pos, close_info, now)
                                ms.position = None
                                ms.last_close_time = now
                        elif rt_price >= pos.take_profit2:
                            close_info = ms.broker.close_position(pos, "tp2_realtime", price=pos.take_profit2)
                            if close_info and close_info.get("closed"):
                                now = datetime.now(timezone.utc)
                                _finalize_trade(ms, pos, close_info, now)
                                ms.position = None
                                ms.last_close_time = now
                    else:
                        if rt_price >= pos.stop_loss:
                            _sl_reason = "sl_realtime" if not pos.tp1_done else "sl_after_tp1"
                            close_info = ms.broker.close_position(pos, _sl_reason, price=pos.stop_loss)
                            if close_info and close_info.get("closed"):
                                now = datetime.now(timezone.utc)
                                _finalize_trade(ms, pos, close_info, now)
                                ms.position = None
                                ms.last_close_time = now
                        elif rt_price <= pos.take_profit2:
                            close_info = ms.broker.close_position(pos, "tp2_realtime", price=pos.take_profit2)
                            if close_info and close_info.get("closed"):
                                now = datetime.now(timezone.utc)
                                _finalize_trade(ms, pos, close_info, now)
                                ms.position = None
                                ms.last_close_time = now
        except Exception:
            traceback.print_exc()


async def _loop():
    while True:
        try:
            payload = await asyncio.to_thread(trading_tick)
            await ws_manager.broadcast({"type": "state", "data": payload})
        except Exception:
            traceback.print_exc()
        await asyncio.sleep(2)


async def _learning_loop():
    """Pretrain hebdomadaire automatique chaque dimanche 22h CET."""
    import pytz
    _CET = pytz.timezone("Europe/Paris")
    while True:
        try:
            now_cet = datetime.now(timezone.utc).astimezone(_CET)
            # Dimanche = weekday 6. Calculer les secondes jusqu'au prochain dimanche 22h00 CET.
            days_to_sunday = (6 - now_cet.weekday()) % 7
            target = now_cet.replace(hour=22, minute=0, second=0, microsecond=0)
            if days_to_sunday == 0 and now_cet >= target:
                days_to_sunday = 7   # ce dimanche est déjà passé → prochain
            target += timedelta(days=days_to_sunday)
            sleep_secs = (target - now_cet).total_seconds()
            logger.info("[LearningLoop] prochain pretrain hebdo dans %.1fh (dimanche 22h CET)", sleep_secs / 3600)
            await asyncio.sleep(max(sleep_secs, 3600))   # au moins 1h entre les vérifications
        except asyncio.CancelledError:
            return
        except Exception:
            traceback.print_exc()
            await asyncio.sleep(3600)
            continue

        with state.lock:
            state.push_alert("info", "[AutoApprenant] Pretrain hebdomadaire — 3 mois glissants")
            _launch_auto_pretrain(label="hebdomadaire", window_months=3, reset=False)


# --------------------------------------------------------------------------- #
# REST API
# --------------------------------------------------------------------------- #

# ---- Authentication --------------------------------------------------------
class LoginRequest(BaseModel):
    username: str
    password: str


@app.get("/")
def root():
    _idx = os.path.join(_FRONTEND_DIST, "index.html")
    if os.path.isfile(_idx):
        return FileResponse(_idx)
    return {"status": "ok", "service": "scalping-bot"}


@app.post("/api/login")
def login(req: LoginRequest):
    """Public endpoint — no auth required. Returns a JWT on success."""
    if not verify_credentials(req.username, req.password):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = create_access_token({"sub": req.username})
    return {"access_token": token, "token_type": "bearer"}


# ---- Protected endpoints ---------------------------------------------------
@app.get("/api/health")
def health(_user: dict = Depends(get_current_user)):
    brokers = {sym: {"name": ms.broker.name, "connected": ms.broker.connected()}
               for sym, ms in state.market_states.items()}
    return {"status": "ok", "brokers": brokers, "mode": state.settings.get("mode")}


@app.get("/api/state")
def get_state(_user: dict = Depends(get_current_user)):
    try:
        return trading_tick()
    except Exception as e:
        return {**_public_state(), "error": str(e)}


# Fetch more raw M5 bars so EMA200 has enough warmup before the displayed window.
# M5: 2500 bars → EMA200 needs 200, leaves 2300 warmup before the last 180 shown.
# M15: 3600 M5 bars → ~1200 M15 bars → ~1020 warmup bars before the last 180 shown.
# H1: 5000 M5 bars → ~416 H1 bars → ~236 warmup bars before the last 180 shown.
_RAW_BARS = {"M5": 2500, "M15": 3600, "H1": 5000}


def _timeframe_frame(ms, tf: str) -> pd.DataFrame:
    """Bougies OHLCV du timeframe demandé, resamplées depuis le M5 du broker.

    Partagé par /api/chart et /api/levels : les niveaux listés en chiffres doivent
    venir exactement des bougies affichées, sinon les deux dérivent en silence.
    """
    m5_raw = ms.broker.get_rates_m5(_RAW_BARS.get(tf.upper(), 2500))
    rule = {"M5": None, "M15": "15min", "H1": "60min"}.get(tf.upper())
    if not rule:
        return m5_raw
    agg = {"open": "first", "high": "max", "low": "min",
           "close": "last", "volume": "sum"}
    return m5_raw.resample(rule, label="right", closed="right").agg(agg).dropna()


@app.get("/api/chart")
def get_chart(tf: str = "M5", symbol: str = "XAUUSD", _user: dict = Depends(get_current_user)):
    """Candles + EMAs + swing S/R for the dashboard chart."""
    ms = state.market_states.get(symbol)
    if ms is None:
        raise HTTPException(status_code=404, detail=f"Unknown market: {symbol}")
    base = _timeframe_frame(ms, tf)
    df = add_indicators(base).tail(180)
    levels = swing_levels(add_indicators(base), lookback=50)

    candles = []
    for ts, row in df.iterrows():
        candles.append({
            "time": ts.isoformat(),
            "open": round(float(row["open"]), 5),
            "high": round(float(row["high"]), 5),
            "low": round(float(row["low"]), 5),
            "close": round(float(row["close"]), 5),
            "ema9": round(float(row["ema9"]), 5),
            "ema21": round(float(row["ema21"]), 5),
            "ema200": round(float(row["ema200"]), 5),
            "rsi": round(float(row["rsi"]), 1),
            "volume": float(row["volume"]),
        })

    # Si le dernier bar OHLCV est périmé (>6 min), ajouter une bougie live
    # pour que le graphique affiche toujours l'heure courante même si le
    # provider de données a du retard (ex : yfinance GC=F, rate-limit TD).
    if candles and tf.upper() == "M5":
        last_ts = pd.Timestamp(candles[-1]["time"])
        if last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize("UTC")
        now_utc = datetime.now(timezone.utc)
        staleness_secs = (now_utc - last_ts.to_pydatetime()).total_seconds()
        if staleness_secs > 360:
            _sym_to_td = {"XAUUSD": "XAU/USD", "EURUSD": "EUR/USD"}
            rt = realtime_feed.get_latest(_sym_to_td.get(symbol, symbol))
            if rt and rt.get("price"):
                live_p = round(float(rt["price"]), 5 if symbol == "EURUSD" else 2)
                now_floor = now_utc.replace(second=0, microsecond=0)
                now_floor = now_floor.replace(minute=(now_floor.minute // 5) * 5)
                candles.append({
                    "time": now_floor.isoformat(),
                    "open": live_p, "high": live_p, "low": live_p, "close": live_p,
                    "ema9": candles[-1]["ema9"],
                    "ema21": candles[-1]["ema21"],
                    "ema200": candles[-1]["ema200"],
                    "rsi": candles[-1]["rsi"],
                    "volume": 0.0,
                })

    markers = []
    for t in db.get_trades_for_day(db.today_utc(), mode=state.settings.get("mode")):
        if t.get("symbol", "XAUUSD") != symbol:
            continue
        markers.append({
            "time": t["entry_time"], "type": "entry",
            "direction": t["direction"], "price": t["entry_price"],
        })
        if t.get("exit_time"):
            markers.append({
                "time": t["exit_time"], "type": "exit",
                "price": t.get("exit_price"), "pnl": t.get("pnl"),
            })

    sweep_c = None
    if ms.config.get("default_strategy", "A") == "C":
        # Stratégie C : le graphique montre ce que la boucle live calcule, en
        # appelant la MÊME fonction sur les MÊMES données (CONTEXT_BARS_M5 du
        # broker, frames refabriquées par strategy_sweep.resample en
        # label="left", comme dans _trading_tick_locked). Recalculer les
        # niveaux ici ferait tôt ou tard désigner au graphique d'autres zones
        # que celles sur lesquelles le bot entre.
        # Le détecteur d'OB générique (strategy.find_order_blocks, Strat A)
        # n'est PAS affiché pour la C : il contredirait l'Order Block retenu.
        from strategy_sweep import evaluate_sweep as _eval_sweep, resample as _rs_sweep
        _m5c = ms.broker.get_rates_m5(CONTEXT_BARS_M5)
        _trace: Dict[str, Any] = {}
        try:
            _eval_sweep(_m5c, _rs_sweep(_m5c, "15min"), _rs_sweep(_m5c, "60min"),
                        _rs_sweep(_m5c, "1D"), now=datetime.now(timezone.utc),
                        _trace=_trace)
        except Exception as exc:  # le graphique ne doit jamais tomber pour ça
            _trace = {"bloque_a": f"erreur: {exc}"}
        sweep_c = _trace
        # Repères des étapes sur les bougies affichées. Les frames de la C sont
        # en label="left" (horodatage = début de bougie) ; celles du graphique
        # M15/H1 en label="right" (fin de bougie). Le repère va donc sur la
        # première bougie affichée qui CONTIENT l'instant : >= en M5 (mêmes
        # horodatages), > au-dessus.
        _cts = [pd.Timestamp(c["time"]) for c in candles]
        _strict = tf.upper() != "M5"

        def _snap(iso):
            t = pd.Timestamp(iso)
            for c, ct in zip(candles, _cts):
                if (ct > t) if _strict else (ct >= t):
                    return c["time"]
            return None

        for _label, _iso in (
            ("Balayage H1", (_trace.get("etape2") or {}).get("bougie_h1")),
            ("OB", (_trace.get("order_block") or {}).get("bougie_m15")),
            ("Cassure M15", _trace.get("cassure_m15")),
        ):
            if _iso and (_t := _snap(_iso)):
                markers.append({"time": _t, "type": "sweep", "text": _label,
                                "direction": "long" if (_trace.get("etape1") or {}).get("sens") == "bullish" else "short"})
        obs = []
        _ob = _trace.get("order_block")
        if _ob:
            _sens = (_trace.get("etape1") or {}).get("sens", "bullish")
            obs = [{"type": _sens, "low": _ob["bas"], "high": _ob["haut"]}]
    elif ms.config.get("default_strategy", "A") == "B":
        # Strategy B (EUR/USD) : le graphique doit afficher les OBs détectés par
        # l'algorithme ICT réellement utilisé par la boucle live (strategy_ict.
        # _find_order_blocks — contrarian + impulse + BOS + non-mitigée [+ liquidité]),
        # pas le détecteur générique de strategy.py (Strat A, sans check de mitigation)
        # qui affichait des OBs contredisant le panel "Conditions d'entrée".
        from strategy_ict import _find_order_blocks as _ict_find_order_blocks
        _df_ict = add_indicators(base)
        _atr_val = float(_df_ict["atr"].iloc[-1]) if len(_df_ict) and "atr" in _df_ict.columns else 0.0
        obs = (
            [{"type": "bullish", "low": ob["low"], "high": ob["high"]}
             for ob in _ict_find_order_blocks(_df_ict, "LONG", _atr_val)]
            + [{"type": "bearish", "low": ob["low"], "high": ob["high"]}
               for ob in _ict_find_order_blocks(_df_ict, "SHORT", _atr_val)]
        )
    else:
        obs = find_order_blocks(add_indicators(base))
    order_blocks = [{"type": ob["type"], "low": round(ob["low"], 5), "high": round(ob["high"], 5)} for ob in obs]

    return {"timeframe": tf.upper(), "symbol": symbol, "candles": candles,
            "levels": levels, "markers": markers, "order_blocks": order_blocks,
            "sweep_c": sweep_c}


@app.get("/api/levels")
def get_levels(tf: str = "M5", symbol: str = "XAUUSD", _user: dict = Depends(get_current_user)):
    """Niveaux en chiffres, à recopier dans MetaTrader 5 — déclenchement manuel.

    Volontairement hors de la boucle de trading : rien ici n'entre dans une
    décision du bot. C'est une aide au tracé, calculée seulement quand on la
    demande, avec un détecteur d'OB plus strict que celui du graphique et un
    plafond dur sur le nombre de zones (cf. levels.py).
    """
    ms = state.market_states.get(symbol)
    if ms is None:
        raise HTTPException(status_code=404, detail=f"Unknown market: {symbol}")
    try:
        df = add_indicators(_timeframe_frame(ms, tf))
        data = levels_mod.build_levels(df, symbol=symbol, timeframe=tf.upper())
        data["text"] = levels_mod.as_text(data)
        return data
    except Exception as exc:
        return {"symbol": symbol, "timeframe": tf.upper(), "price": None,
                "digits": levels_mod.digits_for(symbol), "order_blocks": [],
                "sr": [], "channel": None, "error": str(exc)}


@app.get("/api/trades/report")
def get_trade_report_endpoint(symbol: str | None = None, _user: dict = Depends(get_current_user)):
    return db.get_trade_report(limit=1000, symbol=symbol or None)


@app.get("/api/report/weekly")
def get_weekly_report_endpoint(week: int = 0, symbol: str | None = None, _user: dict = Depends(get_current_user)):
    """Rapport hebdo. week=0 = semaine courante, week=-1 = semaine passée."""
    return db.get_weekly_report(week_offset=week, symbol=symbol or None)


@app.get("/api/report/monthly")
def get_monthly_report_endpoint(month: int = 0, symbol: str | None = None, _user: dict = Depends(get_current_user)):
    """Rapport mensuel. month=0 = mois courant, month=-1 = mois précédent."""
    return db.get_monthly_report(month_offset=month, symbol=symbol or None)


@app.get("/api/trades")
def get_trades(scope: str = "today", _user: dict = Depends(get_current_user)):
    mode = state.settings.get("mode")
    if scope == "today":
        trades = db.get_trades_for_day(db.today_utc(), mode=mode)
    else:
        trades = db.get_recent_trades(200, mode=mode)
    curve = db.get_equity_curve(source="live", limit=500)
    return {"trades": trades, "equity_curve": curve}


@app.post("/api/ai-report")
def get_ai_report(_user: dict = Depends(get_current_user)):
    """Génère un rapport d'analyse IA sur la situation du bot."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise HTTPException(400, detail="ANTHROPIC_API_KEY non configuré")
    try:
        import anthropic as _anthropic
        client = _anthropic.Anthropic(api_key=api_key)

        trade_report = db.get_trade_report(limit=500)
        researcher_status = state.researcher.status() if state.researcher else {}
        risk_status = state.risk.status()

        researcher_text = ""
        if researcher_status.get("results_total", 0) > 0:
            best = researcher_status.get("best_params") or {}
            top3 = researcher_status.get("top3") or []
            researcher_text = (
                f"\nCHERCHEUR DE PARAMÈTRES ({researcher_status['results_total']} expériences) :\n"
                f"Meilleurs params appliqués : {json.dumps(best)}\n"
                f"Top 3 :\n" +
                "\n".join(
                    f"  score={r.get('score',0):.3f} PF={r.get('profit_factor',0):.2f} "
                    f"WR={r.get('win_rate',0)*100:.0f}% n={r.get('total_trades',0)} → {r.get('params')}"
                    for r in top3
                )
            )

        prompt = (
            "Tu es un expert en trading algorithmique, spécialisé dans le scalping XAU/USD (Or).\n"
            "Analyse les données ci-dessous du bot et fournis en français :\n"
            "1. **Bilan de performance** : comment se porte le bot (WR, PF, PnL) ?\n"
            "2. **Points forts et points faibles** identifiés dans les données\n"
            "3. **Conseils concrets** pour améliorer les performances\n"
            "4. **Tendances** : heures/sessions/directions qui marchent ou non\n\n"
            f"{trade_report.get('llm_summary', 'Pas encore de trades.')}\n"
            f"{researcher_text}\n\n"
            f"ÉTAT RISQUE : capital={risk_status.get('capital')}$ "
            f"| trades aujourd'hui={risk_status.get('trades_today')}/{risk_status.get('max_trades_per_day')} "
            f"| PnL jour={risk_status.get('realised_pnl_today')}$\n\n"
            "Sois direct, précis et actionnable. Maximum 400 mots."
        )

        resp = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text.strip()
        return {
            "report": text,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "trades_total": trade_report["stats"]["total"],
        }
    except Exception as exc:
        raise HTTPException(500, detail=str(exc))


@app.get("/api/adaptive-agent/status")
def adaptive_status(_user: dict = Depends(get_current_user)):
    """Agent désactivé (juillet 2026) — voir CLAUDE.md."""
    return {"disabled": True, "reason": "researcher/adaptive désactivés — voir CLAUDE.md"}


@app.post("/api/adaptive-agent/run")
def adaptive_run_now(_user: dict = Depends(get_current_user)):
    """Agent désactivé (juillet 2026) — voir CLAUDE.md."""
    raise HTTPException(400, detail="Agent adaptatif désactivé — voir CLAUDE.md")


@app.get("/api/wf-monitor/status")
def wf_monitor_status(_user: dict = Depends(get_current_user)):
    """Statut du dernier walk-forward automatique périodique (diagnostic seul)."""
    return state.wf_monitor.status()


@app.post("/api/wf-monitor/run")
def wf_monitor_run_now(_user: dict = Depends(get_current_user)):
    """Force un run immédiat du walk-forward automatique (12 fenêtres, ~24 mois)."""
    result = state.wf_monitor.run_now()
    if "error" in result:
        raise HTTPException(400, detail=result["error"])
    return result


@app.post("/api/admin/reset-history")
def reset_all_history(_user: dict = Depends(get_current_user)):
    """Supprime TOUS les trades et remet les stats à zéro. Irréversible."""
    with state.lock:
        result = db.reset_all_trades()
        # Réinitialiser l'état en mémoire (XAU, ES, EUR — toutes les enveloppes)
        state.risk.hydrate_day(
            trades_today=0, pnl_today=0.0,
            start_equity=state.risk.capital,
            blocked=False,
        )
        state.risk.start_equity_today = state.risk.capital
        state._hydrate_today()
    return result


@app.post("/api/admin/cleanup-duplicates")
def cleanup_duplicate_trades(_user: dict = Depends(get_current_user)):
    """Supprime les trades en double (même symbol+direction+entry_price dans la même minute).
    Garde le premier, supprime les suivants. Utile après un bug de double-entrée BOOTSTRAP."""
    with state.lock:
        result = db.delete_duplicate_trades()
        # Resynchroniser le P&L/trade_count du jour après nettoyage (table
        # daily_stats = XAU seul ; ES/EUR sont resynchronisés via _hydrate_today
        # depuis leurs propres enveloppes, pas depuis cette table).
        today = db.today_utc()
        xau_trades_today = db.get_trades_for_day_by_symbol(today, "XAUUSD", mode=state.settings.get("mode"))
        xau_closed_today = [t for t in xau_trades_today if t["status"] == "closed"]
        pnl_today = round(sum(t.get("pnl") or 0.0 for t in xau_closed_today), 2)
        db.update_daily(today, {"pnl": pnl_today, "trade_count": len(xau_trades_today)})
        state._hydrate_today()
    result["pnl_today"] = pnl_today
    result["trades_today"] = len(xau_trades_today)
    return result


@app.get("/api/admin/trade-audit")
def trade_audit_endpoint(start: str, end: str, symbol: str = "XAUUSD",
                         replay: bool = True,
                         _user: dict = Depends(get_current_user)):
    """Diagnostic entrée/sortie de chaque trade clôturé sur [start, end], avec
    détection du faux 'SL après TP1' (bug corrigé le 29/07, cf. PR #310) par
    rejeu des bougies M5 réelles. `replay=false` pour un rapport rapide sans
    accès data (entrée/sortie seulement, pas de vérification du bug)."""
    from trade_audit import audit_trades
    try:
        return audit_trades(start, end, symbol=symbol, replay_sl_after_tp1=replay)
    except Exception as exc:
        raise HTTPException(400, detail=str(exc))


@app.get("/api/admin/override-overlap-audit")
def override_overlap_audit_endpoint(symbol: str = "XAUUSD", _user: dict = Depends(get_current_user)):
    """Liste les trades dont l'entrée est tombée dans une fenêtre où un pretrain/
    walk-forward/Optuna mutait temporairement strategy.*/strategy_ict.* (protégé
    depuis PR #336, mais historiquement pas — voir trading_tick()). Ne couvre que
    les fenêtres enregistrées depuis l'ajout de ce log (strategy_override_windows) ;
    les tests lancés avant ne sont pas vérifiables rétroactivement."""
    return db.find_trades_in_override_windows(symbol=symbol)


@app.get("/api/diagnostics/real-trades-volatility")
def real_trades_volatility_diagnostic(symbol: str = "XAUUSD", _user: dict = Depends(get_current_user)):
    """Diagnostic sur l'historique RÉEL des trades déjà exécutés (pas une simulation
    pretrain) : regroupe par jour calendaire CET et croise le % de sorties
    "early_exit" avec l'ATR M5 réel de ce jour-là — pour vérifier si les jours
    calmes (faible volatilité) produisent disproportionnellement plus d'early_exit,
    plutôt que de le déduire de quelques exemples visuels."""
    try:
        return _pretrain_module.diag_real_trades_by_day_volatility(symbol=symbol)
    except Exception as exc:
        return {"days": [], "correlation_atr_vs_early_exit_pct": None, "error": str(exc)}


@app.get("/api/diagnostics/real-trades-early-exit-by-hour")
def real_trades_early_exit_by_hour_diagnostic(symbol: str = "XAUUSD", _user: dict = Depends(get_current_user)):
    """Diagnostic sur l'historique RÉEL des trades déjà exécutés : taux de sorties
    "early_exit" par heure CET d'entrée — suite à real-trades-volatility (aucun
    lien avec l'ATR moyen du jour), pour vérifier si le moment précis de la
    journée explique mieux le phénomène que la volatilité journalière moyenne."""
    try:
        return _pretrain_module.diag_real_trades_early_exit_by_hour(symbol=symbol)
    except Exception as exc:
        return {"hours": [], "error": str(exc)}


@app.get("/api/diagnostics/real-trades-duration")
def real_trades_duration_diagnostic(symbol: str = "XAUUSD", _user: dict = Depends(get_current_user)):
    """Durée de vie observée des trades RÉELS déjà exécutés, globale et par motif de
    sortie, avec le nombre de trades ayant dépassé MAX_TRADE_MINUTES (gestion de
    position suspendue pendant un repli sur données synthétiques)."""
    try:
        return _pretrain_module.diag_real_trades_duration(symbol=symbol)
    except Exception as exc:
        return {"n": 0, "by_exit_reason": [], "error": str(exc)}


@app.delete("/api/trades/{trade_id}")
def delete_trade_by_id(trade_id: int, _user: dict = Depends(get_current_user)):
    """Supprime manuellement un trade de l'historique et resynchronise le P&L du jour."""
    with state.lock:
        deleted = db.delete_trade(trade_id)
        if not deleted:
            raise HTTPException(404, detail="Trade non trouvé")
        # Resynchroniser le P&L/trade_count du jour depuis la DB (table daily_stats
        # = XAU seul ; ES/EUR resynchronisés via _hydrate_today depuis leurs
        # propres enveloppes).
        today = db.today_utc()
        xau_trades_today = db.get_trades_for_day_by_symbol(today, "XAUUSD", mode=state.settings.get("mode"))
        xau_closed_today = [t for t in xau_trades_today if t["status"] == "closed"]
        pnl_today = round(sum(t.get("pnl") or 0.0 for t in xau_closed_today), 2)
        db.update_daily(today, {"pnl": pnl_today, "trade_count": len(xau_trades_today)})
        state._hydrate_today()
    return {"deleted": trade_id, "pnl_today": pnl_today, "trades_today": len(xau_trades_today)}


@app.get("/api/strategy/blocked-hours")
def get_blocked_hours(_user: dict = Depends(get_current_user)):
    """Retourne la liste des heures CET actuellement bloquées."""
    return {"blocked_hours": sorted(getattr(strategy, "BAD_HOURS_CET", set()))}


@app.post("/api/strategy/blocked-hours/{hour}")
def toggle_blocked_hour(hour: int, _user: dict = Depends(get_current_user)):
    """Active/désactive le blocage d'une heure CET (0-23). Persisté en base."""
    if not (0 <= hour <= 23):
        raise HTTPException(400, detail="Heure invalide (0-23)")
    with state.lock:
        bad = set(getattr(strategy, "BAD_HOURS_CET", set()))
        if hour in bad:
            bad.discard(hour)
            action = "unblocked"
        else:
            bad.add(hour)
            action = "blocked"
        strategy.BAD_HOURS_CET = bad
        db.update_settings({"bad_hours_cet": sorted(bad)})
        state.settings = db.get_settings()
    return {"blocked_hours": sorted(bad), "action": action, "hour": hour}


@app.get("/api/instrument/{symbol}/settings")
def get_instrument_settings_api(symbol: str, _user: dict = Depends(get_current_user)):
    """Paramètres per-instrument (max_trades, risk_pct, daily_stop, bad_hours, bot_enabled)."""
    ms = state.market_states.get(symbol)
    if ms is None:
        raise HTTPException(status_code=404, detail=f"Unknown market: {symbol}")
    return ms.inst_settings


@app.post("/api/instrument/{symbol}/settings")
def update_instrument_settings_api(symbol: str, body: Dict[str, Any],
                                    _user: dict = Depends(get_current_user)):
    """Met à jour les paramètres per-instrument et les persiste en DB."""
    ms = state.market_states.get(symbol)
    if ms is None:
        raise HTTPException(status_code=404, detail=f"Unknown market: {symbol}")
    with state.lock:
        ms.inst_settings = db.update_instrument_settings(symbol, body)
    return ms.inst_settings


@app.post("/api/instrument/{symbol}/toggle")
def toggle_instrument_bot(symbol: str, _user: dict = Depends(get_current_user)):
    """Active/désactive le bot pour un instrument spécifique."""
    ms = state.market_states.get(symbol)
    if ms is None:
        raise HTTPException(status_code=404, detail=f"Unknown market: {symbol}")
    with state.lock:
        new_val = not ms.inst_settings.get("bot_enabled", True)
        ms.inst_settings = db.update_instrument_settings(symbol, {"bot_enabled": new_val})
    return {"symbol": symbol, "bot_enabled": new_val}


@app.post("/api/instrument/{symbol}/blocked-hours/{hour}")
def toggle_instrument_blocked_hour(symbol: str, hour: int,
                                    _user: dict = Depends(get_current_user)):
    """Active/désactive une heure bloquée CET pour un instrument (0-23)."""
    if not (0 <= hour <= 23):
        raise HTTPException(status_code=400, detail="Heure invalide (0-23)")
    ms = state.market_states.get(symbol)
    if ms is None:
        raise HTTPException(status_code=404, detail=f"Unknown market: {symbol}")
    with state.lock:
        bad = set(ms.inst_settings.get("bad_hours_cet", []))
        if hour in bad:
            bad.discard(hour)
            action = "unblocked"
        else:
            bad.add(hour)
            action = "blocked"
        ms.inst_settings = db.update_instrument_settings(symbol, {"bad_hours_cet": sorted(bad)})
    return {"symbol": symbol, "blocked_hours": sorted(bad), "action": action, "hour": hour}


@app.post("/api/risk/reset-daily")
def reset_daily_counter(_user: dict = Depends(get_current_user)):
    """Recalcule le compteur de trades du jour et le P&L depuis la DB.
    Utile après suppression manuelle de trades ou changement de max_trades_per_day."""
    with state.lock:
        today = db.today_utc()
        xau_trades_today = db.get_trades_for_day_by_symbol(today, "XAUUSD", mode=state.settings.get("mode"))
        xau_closed_today = [t for t in xau_trades_today if t["status"] == "closed"]
        pnl_today = round(sum(t.get("pnl") or 0.0 for t in xau_closed_today), 2)
        db.update_daily(today, {"pnl": pnl_today, "trade_count": len(xau_trades_today)})
        state._hydrate_today()
    return {"trades_today": len(xau_trades_today), "pnl_today": pnl_today}


@app.get("/api/settings")
def read_settings(_user: dict = Depends(get_current_user)):
    return state.settings


class SettingsPatch(BaseModel):
    capital: Optional[float] = None
    risk_per_trade_pct: Optional[float] = None
    confirm_risk_change: Optional[bool] = False
    max_trades_per_day: Optional[int] = None
    daily_stop_pct: Optional[float] = None
    bot_enabled: Optional[bool] = None
    spread_pips: Optional[float] = None
    slippage_pips: Optional[float] = None
    session_filter: Optional[bool] = None
    active_markets: Optional[List[str]] = None
    strategy: Optional[str] = None   # "A" (défaut) | "B" (ICT/SMC)


@app.post("/api/settings")
def write_settings(patch: SettingsPatch, _user: dict = Depends(get_current_user)):
    data = patch.dict(exclude_none=True)
    if "risk_per_trade_pct" in data:
        if not data.pop("confirm_risk_change", False):
            raise HTTPException(
                status_code=400,
                detail="Changing risk per trade requires confirm_risk_change=true",
            )
    data.pop("confirm_risk_change", None)
    with state.lock:
        state.settings = db.update_settings(data)
        state.risk.sync_from_settings(state.settings)
        _sync_shared_risk_settings(state.risk_es, state.risk)  # % partagés, capital ES inchangé
        _sync_shared_risk_settings(state.risk_eur, state.risk)  # % partagés, capital EUR inchangé
    return state.settings


@app.post("/api/reset-day")
def reset_day(_user: dict = Depends(get_current_user)):
    """Remet les compteurs journaliers à zéro et débloque le bot sans effacer l'historique."""
    with state.lock:
        today = db.today_utc()
        db.update_daily(today, {"blocked": 0})
        state.risk.start_new_day(state.risk.capital)
        state.risk_es.start_new_day(state.risk_es.capital)
        state.risk_eur.start_new_day(state.risk_eur.capital)
        for ms in state.market_states.values():
            ms.daily_stopped = False
        state.bot_status = "ACTIF"
    state.push_alert("info", "Journée réinitialisée — bot débloqué, compteurs remis à zéro")
    return {"ok": True, "message": "Journée réinitialisée"}


class ModeSwitch(BaseModel):
    mode: str                 # 'paper' | 'live'
    confirm: bool = False
    confirm_again: bool = False


@app.post("/api/mode")
def switch_mode(req: ModeSwitch, _user: dict = Depends(get_current_user)):
    if req.mode not in ("paper", "live"):
        raise HTTPException(status_code=400, detail="mode must be paper|live")
    if req.mode == "live" and not (req.confirm and req.confirm_again):
        raise HTTPException(
            status_code=400,
            detail="Switching to LIVE requires double confirmation "
                   "(confirm=true & confirm_again=true)",
        )
    with state.lock:
        any_open = any(ms.position is not None for ms in state.market_states.values())
        if any_open:
            raise HTTPException(status_code=409,
                                detail="Close all open positions before switching mode")
        state.settings = db.update_settings({"mode": req.mode})
        for sym, ms in state.market_states.items():
            cfg = ms.config
            ms.broker = make_broker(
                req.mode, sym,
                state.settings.get("spread_pips", cfg["spread_pips"]),
                state.settings.get("slippage_pips", cfg["slippage_pips"]),
                cfg["contract_size"],
                cfg.get("pip_size", 0.1),
                data_symbol=cfg.get("data_symbol"),
                price_scale=cfg.get("price_scale", 1.0),
                paper_broker_cls=ESPaperBroker if sym == "ES" else PaperBroker,
            )
        state.push_alert("info", f"Mode basculé sur {req.mode.upper()}")
    first_ms = next(iter(state.market_states.values()))
    return {"mode": req.mode, "broker": first_ms.broker.name,
            "connected": first_ms.broker.connected()}


@app.post("/api/telegram/test")
def telegram_test(_user: dict = Depends(get_current_user)):
    """Envoie un message d'essai et renvoie le motif exact en cas d'échec."""
    err = _telegram_post("✅ <b>Bot XAU/USD</b> — test des alertes Telegram réussi.")
    return {"ok": err is None, "configured": _telegram_configured(), "error": err}


@app.post("/api/close")
def close_now(symbol: str = "XAUUSD", _user: dict = Depends(get_current_user)):
    with state.lock:
        ms = state.market_states.get(symbol)
        if ms is None:
            raise HTTPException(status_code=404, detail=f"Unknown market: {symbol}")
        if ms.position is None:
            raise HTTPException(status_code=404, detail=f"No open position for {symbol}")
        now = datetime.now(timezone.utc)
        info = ms.broker.close_position(ms.position, "manual")
        _finalize_trade(ms, ms.position, info, now)
        ms.position = None
    return {"closed": True, "symbol": symbol}


@app.post("/api/bot/toggle")
def toggle_bot(_user: dict = Depends(get_current_user)):
    with state.lock:
        new_val = not state.settings.get("bot_enabled", True)
        state.settings = db.update_settings({"bot_enabled": new_val})
    return {"bot_enabled": new_val}


@app.post("/api/risk/unblock")
def unblock_risk(_user: dict = Depends(get_current_user)):
    """Force-clear the daily risk block (admin override)."""
    with state.lock:
        state.risk.blocked = False
        state.risk.block_reason = ""
        state.risk_es.blocked = False
        state.risk_es.block_reason = ""
        state.risk_eur.blocked = False
        state.risk_eur.block_reason = ""
        today = db.today_utc()
        db.update_daily(today, {"blocked": 0})
        state.push_alert("info", "🔓 Blocage risk réinitialisé manuellement")
    return {"ok": True, "blocked": False}


@app.post("/api/test/signal")
def test_signal(symbol: str = "XAUUSD", direction: str = "long",
                _user: dict = Depends(get_current_user)):
    """Force a test trade in PAPER mode only. Verifies the full execution pipeline."""
    with state.lock:
        if state.settings.get("mode", "paper") != "paper":
            raise HTTPException(status_code=400, detail="Test signal only available in paper mode")
        ms = state.market_states.get(symbol)
        if ms is None:
            raise HTTPException(status_code=404, detail=f"Unknown market: {symbol}")
        if ms.position is not None:
            raise HTTPException(status_code=409, detail="Position already open — close it first")
        if direction not in ("long", "short"):
            raise HTTPException(status_code=400, detail="direction must be 'long' or 'short'")

        try:
            m5, m15, h1, h4 = build_context(ms.broker)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Could not load market data: {e}")

        cur = m5.iloc[-1]
        entry = float(cur["close"])
        atr_val = float(cur["atr"]) if not pd.isna(cur.get("atr", float("nan"))) else ms.config["atr_min"] * 2
        risk = atr_val * 1.2

        if direction == "long":
            sl = entry - risk
            tp1 = entry + risk
            tp2 = entry + 2.5 * risk
        else:
            sl = entry + risk
            tp1 = entry - risk
            tp2 = entry - 2.5 * risk

        from strategy import Signal
        now = datetime.now(timezone.utc)
        sig = Signal(
            direction=direction, bias="LONG" if direction == "long" else "SHORT",
            session="Test", entry=entry, stop_loss=sl,
            take_profit1=tp1, take_profit2=tp2,
            atr=atr_val, reason="test_signal",
            risk_distance=risk, timestamp=now,
            meta={"triggers": ["test_signal"], "rsi_m5": 50.0, "rsi_m15": 50.0},
        )
        decision = _risk_for(ms).can_open_trade(entry, sl, ms.config["contract_size"])
        if not decision.allowed:
            raise HTTPException(status_code=400, detail=f"Risk manager refused: {decision.reason}")

        _open_trade(ms, sig, decision, now)

    return {
        "status": "ok",
        "symbol": symbol,
        "direction": direction,
        "entry": round(entry, 3),
        "stop_loss": round(sl, 3),
        "take_profit1": round(tp1, 3),
        "message": f"Position TEST ouverte en paper @ {entry:.3f}",
    }


class BacktestRequest(BaseModel):
    start: str
    end: str
    capital: float = 10_000.0
    risk_pct: float = 5.0
    spread_pips: float = 0.3
    slippage_pips: float = 0.1
    max_trades_per_day: int = 4
    daily_stop_pct: float = 100.0
    symbol: str = "XAUUSD"


@app.post("/api/backtest")
async def backtest(req: BacktestRequest, _user: dict = Depends(get_current_user)):
    cfg = BacktestConfig(
        start=req.start, end=req.end, capital=req.capital,
        risk_pct=req.risk_pct, spread_pips=req.spread_pips,
        slippage_pips=req.slippage_pips,
        max_trades_per_day=req.max_trades_per_day,
        daily_stop_pct=req.daily_stop_pct,
        symbol=req.symbol,
    )
    try:
        result = await asyncio.to_thread(run_backtest, cfg)
        return result
    except Exception as exc:
        traceback.print_exc()
        return {"error": str(exc) or "Erreur interne du backtest"}


@app.post("/api/backtest/ict")
async def backtest_ict(req: BacktestRequest, _user: dict = Depends(get_current_user)):
    cfg = BacktestConfig(
        start=req.start, end=req.end, capital=req.capital,
        risk_pct=req.risk_pct, spread_pips=req.spread_pips,
        slippage_pips=req.slippage_pips,
        max_trades_per_day=req.max_trades_per_day,
        daily_stop_pct=req.daily_stop_pct,
        symbol=req.symbol,
        strategy_mode="ict",
    )
    try:
        result = await asyncio.to_thread(run_backtest, cfg)
        return result
    except Exception as exc:
        traceback.print_exc()
        return {"error": str(exc) or "Erreur interne du backtest ICT"}


class OptimizeRequest(BaseModel):
    start: str
    end: str
    symbol: str = "XAUUSD"
    capital: float = 10_000.0
    risk_pct: float = 5.0
    spread_pips: float = 0.3
    slippage_pips: float = 0.1
    max_trades_per_day: int = 4
    daily_stop_pct: float = 100.0


@app.post("/api/optimize")
async def optimize(req: OptimizeRequest, _user: dict = Depends(get_current_user)):
    cfg = OptimizeConfig(
        start=req.start, end=req.end, symbol=req.symbol,
        capital=req.capital, risk_pct=req.risk_pct,
        spread_pips=req.spread_pips, slippage_pips=req.slippage_pips,
        max_trades_per_day=req.max_trades_per_day,
        daily_stop_pct=req.daily_stop_pct,
    )
    result = await asyncio.to_thread(run_optimize, cfg)
    return result


class ApplyParamsRequest(BaseModel):
    adx_min: Optional[float] = None
    rsi_low: Optional[float] = None
    rsi_high: Optional[float] = None
    sl_atr_mult: Optional[float] = None
    sr_proximity: Optional[float] = None


@app.post("/api/optimize/apply")
def optimize_apply(req: ApplyParamsRequest, _user: dict = Depends(get_current_user)):
    """Apply optimised strategy parameters in-memory (no DB persistence)."""
    applied: Dict[str, Any] = {}
    if req.adx_min is not None:
        strategy.ADX_MIN = req.adx_min
        applied["adx_min"] = req.adx_min
    if req.rsi_low is not None:
        strategy.RSI_LOW = req.rsi_low
        applied["rsi_low"] = req.rsi_low
    if req.rsi_high is not None:
        strategy.RSI_HIGH = req.rsi_high
        applied["rsi_high"] = req.rsi_high
    if req.sl_atr_mult is not None:
        strategy.SL_ATR_MULT = req.sl_atr_mult
        applied["sl_atr_mult"] = req.sl_atr_mult
    if req.sr_proximity is not None:
        strategy.SR_PROXIMITY_ATR = req.sr_proximity
        applied["sr_proximity"] = req.sr_proximity
    return {"applied": applied, "message": "Paramètres appliqués en mémoire (non persistés)"}


@app.get("/api/news")
def news():
    state.news.refresh()
    result = state.news.status()
    result["time_blocked"] = state.news.blocked_time_summary(session_fn=active_session)
    return result


@app.get("/api/news-feed")
def news_feed(_user: dict = Depends(get_current_user)):
    """Return upcoming economic events and latest forex news from Finnhub.

    Response shape:
        {
            "upcoming_events": [{"time": "HH:MM", "event": "...",
                                  "currency": "USD", "impact": "high"}, ...],
            "latest_news":     [{"headline": "...", "datetime": <epoch>,
                                  "url": "..."}, ...10 items...]
        }
    Falls back to empty lists when Finnhub is not configured.
    """
    try:
        feed = _fh_module.get_feed()
        upcoming = feed.get_upcoming_events(hours_ahead=24)
        latest = feed.get_forex_news(limit=10)
    except Exception:
        upcoming = []
        latest = []
    return {"upcoming_events": upcoming, "latest_news": latest}


@app.get("/api/macro")
def macro_status():
    return state.macro.status()


@app.get("/api/pattern-stats")
def pattern_stats():
    return db.get_pattern_stats()


# ── Pré-entraînement ─────────────────────────────────────────────────────────
class PretrainRequest(BaseModel):
    start:         str = "2024-01-01"
    end:           str = "2024-12-31"
    symbol:        str = "XAUUSD"
    atr_min:       Optional[float] = None
    reset:         bool = True
    capital:       float = 10_000.0
    risk_pct:      float = 5.0
    strategy_mode: str = "A"
    vwap_session_anchored_override: Optional[bool] = None


@app.post("/api/pretrain")
def start_pretrain(req: PretrainRequest, _user: dict = Depends(get_current_user)):
    """Lance le pré-entraînement en arrière-plan."""
    prog = _pretrain_module.get_progress()
    if prog["running"]:
        return {"ok": False, "message": "Pré-entraînement déjà en cours", "progress": prog}
    _overrides = {}
    if req.vwap_session_anchored_override is not None:
        _overrides["VWAP_SESSION_ANCHORED"] = req.vwap_session_anchored_override
    _pretrain_module.launch_pretrain(
        start=req.start, end=req.end,
        symbol=req.symbol, atr_min=req.atr_min, reset=req.reset,
        capital=req.capital, risk_pct=req.risk_pct,
        strategy_mode=req.strategy_mode,
        extra_overrides=_overrides or None,
    )
    return {"ok": True, "message": "Pré-entraînement lancé", "progress": _pretrain_module.get_progress()}


@app.post("/api/pretrain/cache/clear")
def clear_ohlcv_cache(symbol: Optional[str] = None, _user: dict = Depends(get_current_user)):
    """Vide le cache OHLCV disque (tout ou un symbole) pour forcer un refetch traçable."""
    n = db.ohlcv_cache_clear(symbol)
    return {"ok": True, "cleared": n, "symbol": symbol or "tous"}


# ── Walk-forward ──────────────────────────────────────────────────────────────
_wf_state: Dict[str, Any] = {"running": False, "window": 0, "n_splits": 4, "result": None, "error": None}
_wf_lock  = threading.Lock()


class WalkForwardRequest(BaseModel):
    start: str
    end: str
    n_splits: int = 4
    symbol: str = "XAUUSD"
    capital: float = 10_000.0
    risk_pct: float = 5.0
    strategy_mode: str = "A"
    adx_min_override: Optional[float] = None
    rsi_long_min_override: Optional[float] = None
    rsi_short_max_override: Optional[float] = None
    atr_min_override: Optional[float] = None
    trend_bias_distance_override: Optional[float] = None
    adx_regime_ratio_override: Optional[float] = None
    atr_regime_max_ratio_override: Optional[float] = None
    drawdown_sizing_threshold_override: Optional[float] = None
    drawdown_sizing_factor_override: Optional[float] = None
    vwap_session_anchored_override: Optional[bool] = None
    bad_hours_cet_override: Optional[List[int]] = None
    ob_require_bos_override: Optional[bool] = None
    be_buffer_r_override: Optional[float] = None
    ob_require_liquidity_override: Optional[bool] = None
    early_exit_minutes_override: Optional[float] = None
    adx_min_h1_override: Optional[float] = None   # Strat B (EUR/USD) — strategy_ict.ADX_MIN_H1, 20 par défaut
    ema_slope_filter_override: Optional[bool] = None  # EMA9/21 M5 doivent pencher dans le sens du biais
    ema_slope_lookback_override: Optional[int] = None  # nb bougies M5 pour juger la pente (5 par défaut)
    sl_long_extra_atr_override: Optional[float] = None  # ATR additionnel sur le SL, LONG uniquement
    h4_trend_filter_override: Optional[bool] = None  # exige close H4 vs EMA200 H4 aligné avec le biais
    trail_after_tp1_override: Optional[bool] = None  # trailing ATR après TP1 au lieu du saut unique à BE
    trail_after_tp1_atr_mult_override: Optional[float] = None  # distance du trailing (×ATR)
    trail_after_tp1_long_only_override: Optional[bool] = None  # restreint le trailing au LONG (SHORT garde le saut à BE)
    sr_entry_filter_override: Optional[bool] = None  # bloque l'entrée si un S/R H1 opposé barre la route à l'objectif
    sr_entry_filter_r_override: Optional[float] = None  # objectif visé, en multiples de R (0.7=TP1, 1.8=TP2)
    sr_h1_min_touches_override: Optional[int] = None   # touches minimales pour valider un niveau H1
    sr_h1_tol_atr_override: Optional[float] = None     # largeur de zone H1 (× ATR H1)
    # Géométrie des sorties — jamais testable jusqu'ici (littéraux codés en dur).
    # C'est la seule partie de la stratégie qu'aucune des 8 hypothèses rejetées
    # n'a touchée, alors que le walk-forward montre WR > 50 % avec PF < 1.
    tp1_r_override: Optional[float] = None             # premier objectif, en R (0.7 par défaut)
    tp2_r_override: Optional[float] = None             # second objectif, en R (1.8 par défaut)
    tp1_close_ratio_override: Optional[float] = None   # fraction soldée à TP1 (0.5 par défaut)
    be_after_tp1_override: Optional[bool] = None       # SL ramené à l'entrée après TP1
    # Jeu de timeframes : "M5" (défaut, inchangé) ou "H1" — décale toute la stratégie
    # d'un cran et charge des bougies horaires NATIVES, seul moyen de remonter au-delà
    # de l'historique M5 du fournisseur (~2022).
    timeframe_set: str = "M5"
    # Dimensionnement du SL — jamais testable jusqu'ici. Le MFE médian qui s'écrase
    # quand l'horloge ralentit (1.4-1.7R en M5, 0.75-0.92R en H1) suggère que la règle
    # `SL = 1.8 × ATR` est mal calibrée par rapport au mouvement réellement disponible.
    sl_atr_mult_override: Optional[float] = None       # multiplicateur SL normal (1.8)
    sl_atr_mult_high_override: Optional[float] = None  # multiplicateur en vol. haute (2.0)
    sl_min_atr_mult_override: Optional[float] = None   # plancher SL minimal (1.2)


@app.post("/api/pretrain/walkforward")
def start_walkforward(req: WalkForwardRequest, _user: dict = Depends(get_current_user)):
    """Lance un walk-forward sur n_splits fenêtres indépendantes."""
    with _wf_lock:
        if _wf_state["running"] or _pretrain_module.get_progress()["running"]:
            return {"ok": False, "message": "Un pré-entraînement est déjà en cours"}
        _wf_state.update(running=True, window=0, n_splits=req.n_splits, result=None, error=None)

    def _run():
        try:
            _overrides = {}
            if req.adx_min_override is not None:
                _overrides["ADX_MIN"] = req.adx_min_override
            if req.rsi_long_min_override is not None:
                _overrides["RSI_M5_LONG_MIN"] = req.rsi_long_min_override
            if req.rsi_short_max_override is not None:
                _overrides["RSI_M5_SHORT_MAX"] = req.rsi_short_max_override
            if req.atr_min_override is not None:
                _overrides["ATR_MIN"] = req.atr_min_override
            if req.trend_bias_distance_override is not None:
                _overrides["TREND_BIAS_DISTANCE"] = req.trend_bias_distance_override
            if req.adx_regime_ratio_override is not None:
                _overrides["ADX_REGIME_MIN_RATIO"] = req.adx_regime_ratio_override
            if req.atr_regime_max_ratio_override is not None:
                _overrides["ATR_REGIME_MAX_RATIO"] = req.atr_regime_max_ratio_override
            if req.drawdown_sizing_threshold_override is not None or req.drawdown_sizing_factor_override is not None:
                _overrides["DRAWDOWN_SIZING_ENABLED"] = True
                if req.drawdown_sizing_threshold_override is not None:
                    _overrides["DRAWDOWN_SIZING_THRESHOLD_PCT"] = req.drawdown_sizing_threshold_override
                if req.drawdown_sizing_factor_override is not None:
                    _overrides["DRAWDOWN_SIZING_FACTOR"] = req.drawdown_sizing_factor_override
            if req.vwap_session_anchored_override is not None:
                _overrides["VWAP_SESSION_ANCHORED"] = req.vwap_session_anchored_override
            if req.bad_hours_cet_override is not None:
                _overrides["BAD_HOURS_CET"] = {h for h in req.bad_hours_cet_override if 0 <= h <= 23}
            if req.ob_require_bos_override is not None:
                _overrides["OB_REQUIRE_BOS"] = req.ob_require_bos_override
            if req.be_buffer_r_override is not None:
                _overrides["BE_BUFFER_R"] = req.be_buffer_r_override
            if req.ob_require_liquidity_override is not None:
                _overrides["OB_REQUIRE_LIQUIDITY"] = req.ob_require_liquidity_override
            if req.early_exit_minutes_override is not None:
                _overrides["EARLY_EXIT_MINUTES"] = req.early_exit_minutes_override
            if req.adx_min_h1_override is not None:
                _overrides["ADX_MIN_H1"] = req.adx_min_h1_override
            if req.ema_slope_filter_override is not None:
                _overrides["EMA_SLOPE_FILTER_ENABLED"] = req.ema_slope_filter_override
            if req.ema_slope_lookback_override is not None:
                _overrides["EMA_SLOPE_LOOKBACK"] = req.ema_slope_lookback_override
            if req.sl_long_extra_atr_override is not None:
                _overrides["SL_LONG_EXTRA_ATR"] = req.sl_long_extra_atr_override
            if req.h4_trend_filter_override is not None:
                _overrides["H4_TREND_FILTER_ENABLED"] = req.h4_trend_filter_override
            if req.trail_after_tp1_override is not None:
                _overrides["TRAIL_AFTER_TP1_ENABLED"] = req.trail_after_tp1_override
            if req.trail_after_tp1_atr_mult_override is not None:
                _overrides["TRAIL_AFTER_TP1_ATR_MULT"] = req.trail_after_tp1_atr_mult_override
            if req.trail_after_tp1_long_only_override is not None:
                _overrides["TRAIL_AFTER_TP1_LONG_ONLY"] = req.trail_after_tp1_long_only_override
            if req.sr_entry_filter_override is not None:
                _overrides["SR_ENTRY_FILTER_ENABLED"] = req.sr_entry_filter_override
            if req.sr_entry_filter_r_override is not None:
                _overrides["SR_ENTRY_FILTER_R"] = req.sr_entry_filter_r_override
            if req.sr_h1_min_touches_override is not None:
                _overrides["SR_H1_MIN_TOUCHES"] = req.sr_h1_min_touches_override
            if req.sl_atr_mult_override is not None:
                _overrides["SL_ATR_MULT"] = req.sl_atr_mult_override
            if req.sl_atr_mult_high_override is not None:
                _overrides["SL_ATR_MULT_HIGH"] = req.sl_atr_mult_high_override
            if req.sl_min_atr_mult_override is not None:
                _overrides["SL_MIN_ATR_MULT"] = req.sl_min_atr_mult_override
            if req.tp1_r_override is not None:
                _overrides["TP1_R"] = req.tp1_r_override
            if req.tp2_r_override is not None:
                _overrides["TP2_R"] = req.tp2_r_override
            if req.tp1_close_ratio_override is not None:
                _overrides["TP1_CLOSE_RATIO"] = req.tp1_close_ratio_override
            if req.be_after_tp1_override is not None:
                _overrides["BE_AFTER_TP1"] = req.be_after_tp1_override
            if req.sr_h1_tol_atr_override is not None:
                _overrides["SR_H1_TOL_ATR"] = req.sr_h1_tol_atr_override
            _overrides = _overrides or None
            r = _pretrain_module.run_walk_forward(
                timeframe_set=req.timeframe_set,
                start=req.start, end=req.end,
                n_splits=req.n_splits, symbol=req.symbol,
                capital=req.capital, risk_pct=req.risk_pct,
                strategy_mode=req.strategy_mode,
                extra_overrides=_overrides,
            )
            with _wf_lock:
                _wf_state.update(running=False, window=req.n_splits, result=r)
        except Exception as exc:
            with _wf_lock:
                _wf_state.update(running=False, error=str(exc))

    threading.Thread(target=_run, daemon=True, name="walkforward").start()
    return {"ok": True, "message": f"Walk-forward lancé ({req.n_splits} fenêtres)"}


@app.get("/api/pretrain/walkforward")
def get_walkforward(_user: dict = Depends(get_current_user)):
    with _wf_lock:
        return dict(_wf_state)


# ── Replay du scanner SMC (§11.3 de la spec) ──────────────────────────────────
# Le seul test d'acceptation que la spec pose elle-même : 2–6 signaux/semaine
# attendus, >15 = filtres trop laxistes à corriger AVANT d'écrire l'alerting.
# Il doit tourner ici et pas en local : c'est le seul endroit où les clés de
# données réelles existent. Sur des bougies synthétiques le comptage ne dit rien
# — une marche aléatoire n'a pas de structure, donc pas de confluence.
_smc_replay_lock = threading.Lock()
_smc_replay_state: Dict[str, Any] = {
    "running": False, "done": 0, "total": 0, "signals": 0,
    "result": None, "error": None, "provider": None, "synthetic": None,
    "symbol": None, "started_at": None, "finished_at": None,
}


class SmcReplayRequest(BaseModel):
    symbol: str = "XAUUSD"
    m15_bars: int = 6000          # ~6 mois de M15 en heures de marché


@app.post("/api/smc/replay")
def start_smc_replay(req: SmcReplayRequest, _user: dict = Depends(get_current_user)):
    """Lance le replay en tâche de fond (plusieurs minutes)."""
    with _smc_replay_lock:
        if _smc_replay_state["running"]:
            return {"ok": False, "message": "Un replay est déjà en cours"}
        _smc_replay_state.update(
            running=True, done=0, total=0, signals=0, result=None, error=None,
            provider=None, synthetic=None, symbol=req.symbol,
            started_at=datetime.now(timezone.utc).isoformat(), finished_at=None,
        )

    def _run():
        try:
            from smc import data_feed as _sdf
            from smc import replay as _srp

            m15 = _sdf.get_ohlcv(req.symbol, "M15", req.m15_bars)
            h1 = _sdf.get_ohlcv(req.symbol, "H1", req.m15_bars // 4 + 300)
            h4 = _sdf.get_ohlcv(req.symbol, "H4", req.m15_bars // 16 + 200)
            d1 = _sdf.get_ohlcv(req.symbol, "D1", 400)
            with _smc_replay_lock:
                _smc_replay_state.update(provider=m15.provider,
                                         synthetic=m15.is_synthetic)

            def _progress(done: int, total: int, n: int) -> None:
                with _smc_replay_lock:
                    _smc_replay_state.update(done=done, total=total, signals=n)

            res = _srp.run_replay(m15.df, h1.df, h4.df, d1.df,
                                  symbol=req.symbol, on_progress=_progress)
            with _smc_replay_lock:
                _smc_replay_state.update(
                    running=False, result=res.summary(),
                    signals=len(res.signals),
                    finished_at=datetime.now(timezone.utc).isoformat())
        except Exception as exc:
            with _smc_replay_lock:
                _smc_replay_state.update(
                    running=False, error=str(exc),
                    finished_at=datetime.now(timezone.utc).isoformat())

    threading.Thread(target=_run, daemon=True, name="smc-replay").start()
    return {"ok": True, "message": f"Replay SMC lancé sur {req.symbol}"}


@app.get("/api/smc/replay")
def get_smc_replay(_user: dict = Depends(get_current_user)):
    with _smc_replay_lock:
        return dict(_smc_replay_state)


# ── Order Blocks depuis une capture d'écran ───────────────────────────────────
# Aucune donnée de marché n'est consultée : tout vient des pixels de l'image.
# Une capture pèse quelques Mo au plus ; au-delà on refuse plutôt que de charger
# en mémoire une image qui ne peut pas être un graphique.
SMC_IMAGE_MAX_BYTES = 12 * 1024 * 1024


@app.post("/api/smc/chart-image")
async def smc_chart_image(
    file: UploadFile = File(...),
    cal_y1: Optional[float] = Form(None),
    cal_price1: Optional[float] = Form(None),
    cal_y2: Optional[float] = Form(None),
    cal_price2: Optional[float] = Form(None),
    htf_bias: Optional[str] = Form(None),
    _user: dict = Depends(get_current_user),
):
    """Détecte les Order Blocks sur une capture de graphique et la renvoie annotée.

    La calibration est FACULTATIVE et se donne en QUATRE valeurs : deux points de
    l'image (`cal_y1`, `cal_y2`, en pixels depuis le haut) et le prix lu en face
    de chacun. Sans elle, les zones restent en pixels — visibles sur l'image,
    mais pas transposables en chiffres, et c'est dit explicitement.

    Pourquoi les positions et pas seulement deux prix : une première version
    prenait « prix du haut / prix du bas » en supposant qu'ils correspondaient
    aux extrémités des bougies. C'est faux — ce sont les positions des ÉTIQUETTES
    sur l'axe, qui ne coïncident pas avec les bougies. Vérifié contre une capture
    réelle : la zone du haut sortait à 79 282–79 407 alors qu'elle est à ~78 850.
    Des prix plausibles mais faux sont pires que pas de prix du tout.

    Volontairement pas d'OCR de l'axe : il n'y en a pas ici, et un OCR se trompe
    d'un chiffre sans le signaler — sur un prix, ça donne un niveau faux qui a
    l'air juste.
    """
    import base64

    from smc import chart_image as _ci
    from smc import zones as _zones
    from smc.structure import find_events as _find_events

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Fichier vide")
    if len(data) > SMC_IMAGE_MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image trop lourde (max 12 Mo)")

    try:
        ext = _ci.extract(data)
    except ImportError as exc:
        # Une dépendance absente n'est pas une image illisible. Le message brut
        # (« No module named 'PIL' ») envoyait chercher le défaut du côté de la
        # capture — vécu en production, Pillow n'ayant été déclaré que dans le
        # requirements.txt de la racine, que le build Railway n'installe pas.
        raise HTTPException(
            status_code=503,
            detail=f"Dépendance manquante côté serveur ({exc}). Ce n'est pas "
                   f"ton image : le déploiement est incomplet.")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lecture impossible : {exc}")
    if ext is None:
        return {"ok": False,
                "error": "Aucun graphique en bougies reconnu sur cette image. "
                         "Cadre la zone des bougies, et évite les thèmes noir et "
                         "blanc — sans couleur, rien ne distingue une bougie."}

    events = _find_events(ext.df, 2)
    obs = _zones.find_order_blocks(ext.df, "M15", events=events)
    _zones.update_states(ext.df, obs)

    # Plan chiffré : entrée, stop, cible, R:R, et chaque critère avec sa mesure.
    # `htf_bias` vient de l'utilisateur (son alignement H1/H4), qui ne se lit pas
    # sur une capture M5 — sans lui, le biais est celui de l'image seule.
    from smc import plan as _plan

    analyse = _plan.analyse(ext.df, "M15", htf_bias=htf_bias or None)

    to_price = None
    cal = (cal_y1, cal_price1, cal_y2, cal_price2)
    if any(v is not None for v in cal):
        if any(v is None for v in cal):
            raise HTTPException(
                status_code=400,
                detail="Calibration incomplète : il faut les deux points "
                       "(position + prix pour chacun).")
        try:
            to_price = _ci.calibrate(y_top=cal_y1, price_top=cal_price1,
                                     y_bottom=cal_y2, price_bottom=cal_price2,
                                     height=ext.height)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    def _zone_out(z) -> Dict[str, Any]:
        out = {"type": "haussier" if z.side == "bullish" else "baissier",
               "state": z.state, "index": z.index,
               "displacement_atr": round(z.displacement_atr, 2),
               "low_px": round(z.low, 1), "high_px": round(z.high, 1)}
        if to_price is not None:
            lo, hi = to_price(z.low), to_price(z.high)
            out["low"] = round(min(lo, hi), 2)
            out["high"] = round(max(lo, hi), 2)
        return out

    plan_out = analyse.as_dict()
    if to_price is not None and plan_out.get("plan"):
        pl = plan_out["plan"]
        for clef in ("entry", "stop", "target"):
            pl[clef] = round(to_price(pl[clef]), 2)
        pl["risque"] = round(abs(pl["entry"] - pl["stop"]), 2)
        pl["gain"] = round(abs(pl["target"] - pl["entry"]), 2)
        pl["zone"]["low"], pl["zone"]["high"] = sorted(
            (round(to_price(pl["zone"]["low"]), 2),
             round(to_price(pl["zone"]["high"]), 2)))
        # Le R:R est un RAPPORT de deux distances : il est invariant par
        # changement d'échelle linéaire. On le laisse tel quel plutôt que de le
        # recalculer après arrondi, qui le ferait bouger pour rien.
    plan_out["en_prix"] = to_price is not None

    png = _ci.annotate(data, ext, obs)
    return {
        "ok": True,
        "analyse": plan_out,
        "image": "data:image/png;base64," + base64.b64encode(png).decode(),
        "calibrated": to_price is not None,
        "candles": ext.n_candles,
        "pitch": ext.pitch,
        "periodicity": round(ext.periodicity, 3),
        "zones": [_zone_out(z) for z in obs],
        "note": None if to_price is not None else
                "Zones en pixels. Touche deux repères de prix sur l'image et "
                "saisis leur valeur pour obtenir des niveaux recopiables dans MT5.",
    }


# ── Optimisation Bayésienne (Optuna) ──────────────────────────────────────────
_optuna_state: Dict[str, Any] = {
    "running": False, "progress": 0, "n_trials": 0, "best_score": 0.0,
    "result": None, "error": None,
}
_optuna_lock = threading.Lock()


class OptunaBayesRequest(BaseModel):
    start: str
    end: str
    n_trials: int = 30
    n_splits: int = 3
    symbol: str = "XAUUSD"
    capital: float = 10_000.0
    risk_pct: float = 5.0


@app.post("/api/optimize/bayesian")
def start_bayesian_optimize(req: OptunaBayesRequest, _user: dict = Depends(get_current_user)):
    """Optimisation Bayésienne des seuils stratégie via walk-forward."""
    with _optuna_lock:
        if _optuna_state["running"]:
            return {"ok": False, "message": "Optimisation déjà en cours"}
        _optuna_state.update(
            running=True, progress=0, n_trials=req.n_trials,
            best_score=0.0, result=None, error=None,
        )

    def _cb(done: int, total: int, score: float) -> None:
        with _optuna_lock:
            _optuna_state.update(
                progress=done,
                best_score=max(_optuna_state["best_score"], score),
            )

    def _run():
        try:
            from optimizer import run_optuna_optimize
            r = run_optuna_optimize(
                start=req.start, end=req.end,
                n_trials=req.n_trials, n_splits=req.n_splits,
                symbol=req.symbol, capital=req.capital, risk_pct=req.risk_pct,
                progress_cb=_cb,
            )
            with _optuna_lock:
                _optuna_state.update(running=False, result=r)
        except Exception as exc:
            with _optuna_lock:
                _optuna_state.update(running=False, error=str(exc))

    threading.Thread(target=_run, daemon=True, name="optuna").start()
    return {"ok": True, "message": f"Optimisation Bayésienne lancée ({req.n_trials} essais)"}


@app.get("/api/optimize/bayesian")
def get_bayesian_optimize(_user: dict = Depends(get_current_user)):
    with _optuna_lock:
        return dict(_optuna_state)


# ── Multi-period pretrain ─────────────────────────────────────────────────────
_multi_state: dict = {"running": False, "current": 0, "total": 3, "results": [], "error": None}
_multi_lock = threading.Lock()


@app.post("/api/pretrain/multi")
def start_multi_pretrain(req: PretrainRequest, _user: dict = Depends(get_current_user)):
    """Lance le pré-entraînement sur 3 périodes de 6 mois consécutives."""
    with _multi_lock:
        if _multi_state["running"] or _pretrain_module.get_progress()["running"]:
            return {"ok": False, "message": "Un pré-entraînement est déjà en cours"}
        _multi_state.update(running=True, current=0, total=3, results=[], error=None)

    from datetime import date, timedelta
    today = date.today()

    def _period(months_end: int, months_start: int) -> tuple[str, str]:
        end   = today - timedelta(days=months_end * 30)
        start = today - timedelta(days=months_start * 30)
        return start.isoformat(), end.isoformat()

    periods = [_period(0, 6), _period(6, 12), _period(12, 18)]
    def _label(start, end): return f"{start[:7]} → {end[:7]}"
    labels  = [_label(s, e) for s, e in periods]

    def _run():
        results = []
        try:
            for i, ((start, end), label) in enumerate(zip(periods, labels)):
                with _multi_lock:
                    _multi_state["current"] = i + 1
                r = _pretrain_module.run_pretrain(
                    start=start, end=end,
                    symbol=req.symbol, atr_min=req.atr_min,
                    reset=(i == 0 and req.reset),
                    capital=req.capital, risk_pct=req.risk_pct,
                    strategy_mode=req.strategy_mode,
                )
                n = r.get("n_trades", 0)
                n_sl = r.get("false_stops", {}).get("n_sl_direct", 0)
                diag = r.get("indicator_diagnostic", {})
                _sl  = diag.get("SL_direct", {}) or {}
                _tp2 = diag.get("TP2", {}) or {}
                results.append({
                    "label":         label,
                    "start":         start,
                    "end":           end,
                    "n_trades":      n,
                    "win_rate":      r.get("win_rate", 0),
                    "profit_factor": r.get("profit_factor", 0),
                    "net_pnl":       r.get("net_pnl", 0),
                    "sl_direct_pct": round(n_sl / max(n, 1) * 100, 1),
                    "avg_win":       r.get("avg_win", 0),
                    "avg_loss":      r.get("avg_loss", 0),
                    "equity_curve":  [{"equity": p["equity"]} for p in r.get("equity_curve", [])],
                    "diag_sl":  {"n": _sl.get("n", 0), "rsi_m5": _sl.get("rsi_m5"), "adx_h1": _sl.get("adx_h1"), "atr": _sl.get("atr"), "london_pct": _sl.get("london_pct")},
                    "diag_tp2": {"n": _tp2.get("n", 0), "rsi_m5": _tp2.get("rsi_m5"), "adx_h1": _tp2.get("adx_h1"), "atr": _tp2.get("atr"), "london_pct": _tp2.get("london_pct")},
                    "wr_by_hour":    r.get("wr_by_hour", {}),
                })
        except Exception as exc:
            with _multi_lock:
                _multi_state["error"] = str(exc)
        finally:
            with _multi_lock:
                _multi_state.update(running=False, results=results)

    threading.Thread(target=_run, daemon=True, name="pretrain-multi").start()
    return {"ok": True, "message": "Multi-périodes lancé"}


@app.get("/api/pretrain/multi")
def get_multi_pretrain(_user: dict = Depends(get_current_user)):
    """Statut et résultats du multi-period pretrain."""
    with _multi_lock:
        return dict(_multi_state)


@app.get("/api/pretrain/status")
def pretrain_status(_user: dict = Depends(get_current_user)):
    """Progression du pré-entraînement en cours + derniers résultats par stratégie."""
    prog = _pretrain_module.get_progress()
    prog["last_by_strategy"] = _pretrain_module.get_last_results()
    return prog


@app.get("/api/pretrain/trades")
def pretrain_trades(
    filter: str = "all",
    offset: int = 0,
    limit: int = 50,
    _user: dict = Depends(get_current_user),
):
    """Log détaillé des trades du dernier pré-entraînement, avec pagination."""
    prog = _pretrain_module.get_progress()
    result = prog.get("last_result") or {}
    log = result.get("trades_log", [])
    if filter == "losses":
        log = [t for t in log if not t["won"]]
    elif filter == "wins":
        log = [t for t in log if t["won"]]
    return {
        "total":  len(log),
        "offset": offset,
        "limit":  limit,
        "trades": log[offset: offset + limit],
    }


@app.get("/api/pretrain/stats")
def pretrain_stats(_user: dict = Depends(get_current_user)):
    """Stats agrégées du dernier pré-entraînement pour diagnostic stratégie."""
    from collections import defaultdict
    import statistics as _st

    prog = _pretrain_module.get_progress()
    result = prog.get("last_result") or {}
    log = result.get("trades_log", [])
    if not log:
        return {"error": "Pas de trades disponibles — lancez un pré-entraînement"}

    total = len(log)
    losses = [t for t in log if not t["won"]]
    wins   = [t for t in log if t["won"]]

    # ── Décomposition par raison de sortie ──────────────────────────────────
    buckets: dict = defaultdict(lambda: {"count": 0, "pnl": 0.0, "mae_r": [], "mfe_r": []})
    for t in log:
        b = buckets[t["exit_reason"]]
        b["count"] += 1
        b["pnl"]   += t["pnl"]
        b["mae_r"].append(t["mae_r"])
        b["mfe_r"].append(t["mfe_r"])

    exit_reasons = {
        er: {
            "count":     d["count"],
            "pct":       round(d["count"] / total * 100, 1),
            "avg_pnl":   round(d["pnl"] / d["count"], 2),
            "avg_mae_r": round(_st.mean(d["mae_r"]), 2) if d["mae_r"] else 0.0,
            "avg_mfe_r": round(_st.mean(d["mfe_r"]), 2) if d["mfe_r"] else 0.0,
        }
        for er, d in sorted(buckets.items(), key=lambda x: -x[1]["count"])
    }

    # ── WR par session × direction ───────────────────────────────────────────
    sd: dict = defaultdict(lambda: {"n": 0, "wins": 0})
    for t in log:
        key = f"{t.get('session', '?')}_{t['direction']}"
        sd[key]["n"]    += 1
        sd[key]["wins"] += int(t["won"])

    by_session_dir = {
        k: {"n": v["n"], "wins": v["wins"], "wr": round(v["wins"] / v["n"], 3)}
        for k, v in sorted(sd.items())
    }

    # ── Patterns les plus fréquents dans pertes vs gains ────────────────────
    pat_loss: dict = defaultdict(int)
    pat_win:  dict = defaultdict(int)
    for t in log:
        bucket = pat_win if t["won"] else pat_loss
        for p in (t.get("patterns") or []):
            bucket[p] += 1

    # ── Near-wins & lucky wins ───────────────────────────────────────────────
    near_wins_pct  = round(sum(1 for t in losses if t["mfe_r"] >= 0.5) / len(losses) * 100, 1) if losses else 0.0
    lucky_wins_pct = round(sum(1 for t in wins   if t["mae_r"] >= 0.5) / len(wins)   * 100, 1) if wins   else 0.0

    # ── False stops (SL direct → prix atteint TP1 dans les 10 bougies) ────────
    false_stops_data = result.get("false_stops", {})
    false_stops_pct  = false_stops_data.get("pct_false_stops", 0.0)

    # ── False breakevens (sl_after_tp1 → prix atteint TP2 dans les 20 bougies)
    false_be_data = result.get("false_breakevens", {})
    false_be_pct  = false_be_data.get("pct_false_bes", None)
    false_be_n    = false_be_data.get("n_sl_after_tp1", 0)

    # ── False early exits (early_exit → prix atteint TP1 dans les 12 bougies) ──
    false_ee_data = result.get("false_early_exits", {})
    false_ee_pct  = false_ee_data.get("pct_false_early_exits", None)
    false_ee_n    = false_ee_data.get("n_early_exit", 0)

    # ── Couverture réelle des données ──────────────────────────────────────────
    data_cov = result.get("data_coverage", {})

    return {
        "total":               total,
        "n_wins":              len(wins),
        "n_losses":            len(losses),
        "exit_reasons":        exit_reasons,
        "by_session_dir":      by_session_dir,
        "top_patterns_losses": sorted(pat_loss.items(), key=lambda x: -x[1])[:6],
        "top_patterns_wins":   sorted(pat_win.items(),  key=lambda x: -x[1])[:6],
        "near_wins_pct":       near_wins_pct,
        "lucky_wins_pct":      lucky_wins_pct,
        "false_stops_pct":     false_stops_pct,
        "false_be_pct":        false_be_pct,
        "false_be_n":          false_be_n,
        "false_ee_pct":        false_ee_pct,
        "false_ee_n":          false_ee_n,
        "data_coverage":       data_cov,
        "indicator_diagnostic":  result.get("indicator_diagnostic", {}),
        "wr_by_pattern":         result.get("wr_by_pattern", {}),
        "wr_by_session":         result.get("wr_by_session", {}),
        "wr_by_hour":            result.get("wr_by_hour", {}),
        "rejection_counts":      result.get("rejection_counts", {}),
        "false_stop_spike_stats": result.get("false_stop_spike_stats"),
        "false_stop_by_hour":    result.get("false_stop_by_hour", {}),
        "false_stop_by_sl_dist": result.get("false_stop_by_sl_dist", {}),
        "false_stop_by_body":    result.get("false_stop_by_body", {}),
        "diag_by_dow":           result.get("diag_by_dow", {}),
        "diag_by_direction":     result.get("diag_by_direction", {}),
        "diag_by_direction_regime": result.get("diag_by_direction_regime", {}),
        "diag_by_direction_exit_reason": result.get("diag_by_direction_exit_reason", {}),
    }


@app.post("/api/pattern-stats/reset")
def reset_pattern_stats(keep_symbol: Optional[str] = None,
                        _user: dict = Depends(get_current_user)):
    """
    Remet les poids de patterns à neutre.
    keep_symbol (ex: 'XAUUSD'): reconstruit les stats depuis l'historique
    de ce symbole, efface le reste. Utile pour purger les trades EUR/USD
    défectueux sans perdre l'apprentissage sur l'or.
    """
    replayed = db.reset_pattern_stats(rebuild_from_symbol=keep_symbol)
    state.pattern_weights = db.get_pattern_stats()
    if keep_symbol:
        state.push_alert("info",
            f"Stats patterns réinitialisées — {replayed} trades {keep_symbol} rejoués, "
            f"apprentissage EUR/USD effacé")
    else:
        state.push_alert("info", "Statistiques des patterns réinitialisées — poids remis à neutre")
    return {"ok": True, "replayed": replayed,
            "message": f"Pattern stats réinitialisées ({replayed} trades rejoués)"}


@app.get("/api/agent")
async def get_agent_status(user=Depends(get_current_user)):
    """Return current Agent IA status (running, last/next run, sharpe, params)."""
    return state.agent.status()


@app.get("/api/agent/history")
async def get_agent_history(user=Depends(get_current_user)):
    """Return the list of past Agent IA optimization runs (newest first)."""
    return state.agent.history()


@app.get("/api/live-agent")
async def get_live_agent_status(user=Depends(get_current_user)):
    """Statut de l'agent adaptatif live XAUUSD (paramètres actuels, WR glissant, ajustements)."""
    return state.live_agent.status()


class LiveAgentParamsRequest(BaseModel):
    params: Dict[str, float]

@app.post("/api/live-agent/params")
async def set_live_agent_params(req: LiveAgentParamsRequest, user=Depends(get_current_user)):
    """Force-apply specific live-agent params (RSI_M5_LONG_MIN, ADX_MIN, etc.) and persist."""
    updated = state.live_agent.force_params(req.params)
    return {"applied": updated}


# ── Portfolio index ─────────────────────────────────────────────────────────
from portfolio_index import (
    PortfolioIndexEngine, TargetAllocation, PaperAdapter, ScheduledRebalancer
)

_portfolio_engine: Optional[PortfolioIndexEngine] = None
_portfolio_rebalancer: Optional[ScheduledRebalancer] = None


def _get_portfolio_engine() -> PortfolioIndexEngine:
    global _portfolio_engine
    if _portfolio_engine is None:
        # Default equal-weight across active markets
        symbols = list(MARKET_CONFIG.keys())
        w = 1.0 / len(symbols)
        target = TargetAllocation({s: w for s in symbols})
        broker = PaperAdapter()
        _portfolio_engine = PortfolioIndexEngine(
            target, broker, total_capital=10_000.0
        )
    return _portfolio_engine


class PortfolioTargetRequest(BaseModel):
    weights: dict
    dry_run: bool = False


@app.get("/api/portfolio")
async def get_portfolio_status(user=Depends(get_current_user)):
    """Current portfolio drift vs target allocation."""
    return _get_portfolio_engine().status()


@app.post("/api/portfolio/target")
async def set_portfolio_target(req: PortfolioTargetRequest, user=Depends(get_current_user)):
    """Update target allocation and optionally trigger immediate rebalance."""
    engine = _get_portfolio_engine()
    engine.update_target(req.weights)
    if not req.dry_run:
        result = engine.rebalance(dry_run=False)
        return {
            "message": "Target updated and rebalanced",
            "executed": len(result.executed),
            "total_usd_traded": result.total_usd_traded,
        }
    result = engine.rebalance(dry_run=True)
    return {
        "message": "Target updated (dry run — no orders sent)",
        "would_execute": len(result.executed),
        "preview": [
            {"symbol": o.symbol, "action": o.action,
             "lots": o.lots, "usd_amount": round(o.usd_amount, 2)}
            for o in result.executed
        ],
    }


@app.post("/api/portfolio/rebalance")
async def trigger_rebalance(user=Depends(get_current_user)):
    """Manually trigger a rebalance cycle."""
    result = _get_portfolio_engine().rebalance(dry_run=False)
    return {
        "executed": len(result.executed),
        "skipped": len(result.skipped),
        "total_usd_traded": round(result.total_usd_traded, 2),
        "orders": [
            {"symbol": o.symbol, "action": o.action,
             "lots": o.lots, "usd": round(o.usd_amount, 2), "reason": o.reason}
            for o in result.executed
        ],
    }


@app.get("/api/data-provider")
def data_provider_status():
    """Which market-data providers are configured / currently usable."""
    import data_provider
    import os

    # Current provider per market (from cached broker state)
    current = {}
    for sym, ms in state.market_states.items():
        p = getattr(getattr(ms.broker, "data", None), "provider", None)
        current[sym] = p

    # Test a live fetch for each market to see what actually works
    test_results = {}
    for sym in state.market_states:
        try:
            _, prov = data_provider.get_m5(bars=10, symbol=sym)
            test_results[sym] = {"provider": prov, "ok": True}
        except Exception as e:
            test_results[sym] = {"provider": "error", "ok": False, "error": str(e)}

    return {
        "configured": os.environ.get("XAU_DATA_PROVIDER", "auto"),
        "available": data_provider.available_providers(),
        "current_per_market": current,
        "live_test": test_results,
        "twelvedata_key_set": bool(os.environ.get("TWELVEDATA_API_KEY", "").strip()),
        "twelvedata_backtest_keys_set": {
            "TWELVEDATA_API_KEY_BACKTEST":   bool(os.environ.get("TWELVEDATA_API_KEY_BACKTEST", "").strip()),
            "TWELVEDATA_API_KEY_BACKTEST_2": bool(os.environ.get("TWELVEDATA_API_KEY_BACKTEST_2", "").strip()),
        },
        "last_errors": data_provider.get_last_errors(),
    }


@app.get("/api/cot")
def get_cot(_user: dict = Depends(get_current_user)):
    """
    Return the latest CFTC Commitments of Traders data for Gold (XAUUSD).
    Cached for 6 hours — data is published weekly on Fridays.
    """
    try:
        return cot_report.get_cot_data()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"COT data unavailable: {exc}")


@app.get("/api/sentiment")
def get_sentiment(_user: dict = Depends(get_current_user)):
    """
    Return retail trader sentiment for XAUUSD and EURUSD.
    Primary source: Myfxbook community outlook (scraping).
    Fallback: COT-derived proxy for XAUUSD, static 50/50 for EURUSD.
    Cached for 15 minutes.
    """
    try:
        return retail_sentiment.get_sentiment()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Sentiment data unavailable: {exc}")


@app.get("/api/fed")
def get_fed(_user: dict = Depends(get_current_user)):
    """Fed rate direction, real interest rates, and central bank gold positioning."""
    try:
        from fred_feed import get_gold_macro_bias
        return get_gold_macro_bias()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"FRED data unavailable: {exc}")


@app.get("/api/correlations")
def get_correlations(_user: dict = Depends(get_current_user)):
    """
    Return 20-period rolling Pearson correlation of XAU/USD daily returns
    against key correlated/anti-correlated assets.
    Cached for 30 minutes — data updates slowly (daily close prices).
    """
    try:
        return corr_engine.get_correlations()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Correlation data unavailable: {exc}")


# ── RL Agent endpoints ───────────────────────────────────────────────────────
from rl_trainer import RLTrainer as _RLTrainer

_rl_trainers: Dict[str, _RLTrainer] = {}


def _get_rl_trainer(symbol: str = "XAUUSD") -> _RLTrainer:
    if symbol not in _rl_trainers:
        # ES n'a pas de flux gratuit : il passe par le proxy SPY ×10, exactement
        # comme la boucle live (MARKET_CONFIG) et pretrain_es. Sans ça, "ES"
        # partait tel quel au data_provider — qui renvoyait de l'or en silence.
        _cfg = MARKET_CONFIG.get(symbol, {})
        trainer = _RLTrainer(symbol=symbol,
                             data_symbol=_cfg.get("data_symbol"),
                             price_scale=_cfg.get("price_scale", 1.0))
        trainer.start_auto()
        _rl_trainers[symbol] = trainer
    return _rl_trainers[symbol]


# Pre-warm RL trainers for active markets on startup
def _init_rl_trainers():
    for sym in state.market_states:
        _get_rl_trainer(sym)

threading.Thread(target=_init_rl_trainers, daemon=True, name="rl-init").start()


@app.get("/api/rl")
async def get_rl_status(symbol: str = "XAUUSD", user=Depends(get_current_user)):
    """RL agent status: training state, paper trading metrics, promotion flag."""
    return _get_rl_trainer(symbol).status()


@app.post("/api/rl/train")
async def start_rl_training(symbol: str = "XAUUSD", user=Depends(get_current_user)):
    """Launch RL training in the background (non-blocking)."""
    trainer = _get_rl_trainer(symbol)
    if trainer._training:
        raise HTTPException(status_code=409, detail="Training already in progress")
    trainer.train(blocking=False)
    return {"message": f"Training started for {symbol} ({trainer.backend()})"}


@app.post("/api/rl/paper")
async def start_rl_paper(symbol: str = "XAUUSD", user=Depends(get_current_user)):
    """Start live paper-trading loop for the RL agent."""
    trainer = _get_rl_trainer(symbol)
    if not trainer._agent:
        raise HTTPException(status_code=400, detail="No model — train first")
    trainer.run_paper_loop()
    return {"message": f"Paper loop started for {symbol}"}


@app.post("/api/rl/validate")
async def validate_rl(symbol: str = "XAUUSD", user=Depends(get_current_user)):
    """Evaluate current RL model on held-out data and return metrics."""
    trainer = _get_rl_trainer(symbol)
    metrics = await asyncio.to_thread(trainer.validate)
    if metrics is None:
        raise HTTPException(status_code=400, detail="No model or no validation data")
    return vars(metrics)


@app.get("/api/rl/history")
async def get_rl_history(symbol: str = "XAUUSD", user=Depends(get_current_user)):
    """Return the list of past RL training sessions (newest first)."""
    return _get_rl_trainer(symbol).history()


# --------------------------------------------------------------------------- #
# WebSocket endpoint
# --------------------------------------------------------------------------- #
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        try:
            await ws.send_text(json.dumps(
                {"type": "state", "data": await asyncio.to_thread(trading_tick)},
                default=str))
        except Exception:
            pass
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
    except Exception:
        ws_manager.disconnect(ws)


# --------------------------------------------------------------------------- #
# ES (S&P 500 E-mini) — endpoints indépendants
# --------------------------------------------------------------------------- #

class ESPretrainRequest(BaseModel):
    start:    str
    end:      str
    capital:  float = 50_000.0
    risk_pct: float = 1.0
    params:   Optional[Dict[str, Any]] = None


# Copie éditable de strategy_es.DEFAULTS (pas un duplicata à la main : la
# dernière fois que ces deux dicts ont divergé — session RTH ici, 24h dans
# DEFAULTS après le fix ci-dessus — le panel affichait des seuils obsolètes).
_es_settings: Dict[str, Any] = dict(strategy_es.DEFAULTS)
_es_settings_lock = threading.Lock()


@app.get("/api/es/settings")
def get_es_settings(_user: dict = Depends(get_current_user)):
    with _es_settings_lock:
        return dict(_es_settings)


@app.post("/api/es/settings")
def update_es_settings(body: Dict[str, Any], _user: dict = Depends(get_current_user)):
    with _es_settings_lock:
        # Accepter toutes les clés connues + nouvelles
        for k, v in body.items():
            _es_settings[k] = v
        return dict(_es_settings)


@app.post("/api/es/pretrain")
def start_es_pretrain(req: ESPretrainRequest, _user: dict = Depends(get_current_user)):
    prog = _pretrain_es_module.get_progress_es()
    if prog["running"]:
        return {"ok": False, "message": "Pré-entraînement ES déjà en cours", "progress": prog}
    with _es_settings_lock:
        base_params = dict(_es_settings)
    if req.params:
        base_params.update(req.params)
    _pretrain_es_module.launch_pretrain_es(
        start=req.start, end=req.end,
        params=base_params,
        capital=req.capital, risk_pct=req.risk_pct,
    )
    return {"ok": True, "message": "Pré-entraînement ES lancé", "progress": _pretrain_es_module.get_progress_es()}


@app.get("/api/es/pretrain/status")
def get_es_pretrain_status(_user: dict = Depends(get_current_user)):
    return _pretrain_es_module.get_progress_es()


@app.get("/api/es/pretrain/result")
def get_es_pretrain_result(_user: dict = Depends(get_current_user)):
    prog = _pretrain_es_module.get_progress_es()
    result = prog.get("last_result")
    if result is None:
        return {"ok": False, "message": "Aucun résultat disponible"}
    return result


class ESWalkForwardRequest(BaseModel):
    start:    str
    end:      str
    n_splits: int   = 4
    capital:  float = 50_000.0
    risk_pct: float = 1.0
    params:   Optional[Dict[str, Any]] = None


@app.post("/api/es/pretrain/walkforward")
def start_es_walkforward(req: ESWalkForwardRequest, _user: dict = Depends(get_current_user)):
    wf = _pretrain_es_module.get_wf_progress_es()
    if wf["running"] or _pretrain_es_module.get_progress_es()["running"]:
        return {"ok": False, "message": "Un prétrain ES est déjà en cours"}
    with _es_settings_lock:
        base_params = dict(_es_settings)
    if req.params:
        base_params.update(req.params)
    _pretrain_es_module.launch_walkforward_es(
        start=req.start, end=req.end,
        n_splits=req.n_splits, params=base_params,
        capital=req.capital, risk_pct=req.risk_pct,
    )
    return {"ok": True, "message": f"Walk-forward ES lancé ({req.n_splits} fenêtres)"}


@app.get("/api/es/pretrain/walkforward")
def get_es_walkforward(_user: dict = Depends(get_current_user)):
    return _pretrain_es_module.get_wf_progress_es()


@app.get("/api/es/dom")
async def get_es_dom_signal(_user: dict = Depends(get_current_user)):
    return {"signal": None, "message": "Connecter NinjaTrader DOMScanner sur /api/es/dom (POST)"}


@app.post("/api/es/dom")
async def post_es_dom_signal(body: Dict[str, Any]):
    logger.info("[ES DOM] signal reçu: %s", body)
    return {"ok": True, "received": body}


# --------------------------------------------------------------------------- #
# ES H1 (S&P 500 E-mini, bougies 1 heure) — endpoints indépendants
# Voir strategy_es_h1.py / pretrain_es_h1.py — signal + gestion de trade
# entièrement H1, SL/TP en multiples d'ATR/R, flatten forcé avant clôture RTH.
# --------------------------------------------------------------------------- #

class ESH1PretrainRequest(BaseModel):
    start:    str
    end:      str
    capital:  float = 50_000.0
    risk_pct: float = 1.0
    params:   Optional[Dict[str, Any]] = None


_es_h1_settings: Dict[str, Any] = dict(_pretrain_es_h1_module.strat.DEFAULTS)
_es_h1_settings_lock = threading.Lock()


@app.get("/api/es-h1/settings")
def get_es_h1_settings(_user: dict = Depends(get_current_user)):
    with _es_h1_settings_lock:
        return dict(_es_h1_settings)


@app.post("/api/es-h1/settings")
def update_es_h1_settings(body: Dict[str, Any], _user: dict = Depends(get_current_user)):
    with _es_h1_settings_lock:
        for k, v in body.items():
            _es_h1_settings[k] = v
        return dict(_es_h1_settings)


@app.post("/api/es-h1/pretrain")
def start_es_h1_pretrain(req: ESH1PretrainRequest, _user: dict = Depends(get_current_user)):
    prog = _pretrain_es_h1_module.get_progress_es_h1()
    if prog["running"]:
        return {"ok": False, "message": "Pré-entraînement ES H1 déjà en cours", "progress": prog}
    with _es_h1_settings_lock:
        base_params = dict(_es_h1_settings)
    if req.params:
        base_params.update(req.params)
    _pretrain_es_h1_module.launch_pretrain_es_h1(
        start=req.start, end=req.end,
        params=base_params,
        capital=req.capital, risk_pct=req.risk_pct,
    )
    return {"ok": True, "message": "Pré-entraînement ES H1 lancé", "progress": _pretrain_es_h1_module.get_progress_es_h1()}


@app.get("/api/es-h1/pretrain/status")
def get_es_h1_pretrain_status(_user: dict = Depends(get_current_user)):
    return _pretrain_es_h1_module.get_progress_es_h1()


@app.get("/api/es-h1/pretrain/result")
def get_es_h1_pretrain_result(_user: dict = Depends(get_current_user)):
    prog = _pretrain_es_h1_module.get_progress_es_h1()
    result = prog.get("last_result")
    if result is None:
        return {"ok": False, "message": "Aucun résultat disponible"}
    return result


class ESH1WalkForwardRequest(BaseModel):
    start:    str
    end:      str
    n_splits: int   = 4
    capital:  float = 50_000.0
    risk_pct: float = 1.0
    params:   Optional[Dict[str, Any]] = None


@app.post("/api/es-h1/pretrain/walkforward")
def start_es_h1_walkforward(req: ESH1WalkForwardRequest, _user: dict = Depends(get_current_user)):
    wf = _pretrain_es_h1_module.get_wf_progress_es_h1()
    if wf["running"] or _pretrain_es_h1_module.get_progress_es_h1()["running"]:
        return {"ok": False, "message": "Un prétrain ES H1 est déjà en cours"}
    with _es_h1_settings_lock:
        base_params = dict(_es_h1_settings)
    if req.params:
        base_params.update(req.params)
    _pretrain_es_h1_module.launch_walkforward_es_h1(
        start=req.start, end=req.end,
        n_splits=req.n_splits, params=base_params,
        capital=req.capital, risk_pct=req.risk_pct,
    )
    return {"ok": True, "message": f"Walk-forward ES H1 lancé ({req.n_splits} fenêtres)"}


@app.get("/api/es-h1/pretrain/walkforward")
def get_es_h1_walkforward(_user: dict = Depends(get_current_user)):
    return _pretrain_es_h1_module.get_wf_progress_es_h1()


# SPA fallback — any unknown path serves index.html so React Router can handle it
@app.get("/{full_path:path}")
def spa_fallback(full_path: str):
    _idx = os.path.join(_FRONTEND_DIST, "index.html")
    if os.path.isfile(_idx):
        return FileResponse(_idx)
    raise HTTPException(status_code=404, detail="Not found")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
