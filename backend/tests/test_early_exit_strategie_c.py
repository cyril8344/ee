"""La C n'a pas de sortie anticipée à 15 min (demande de Cyril, 30/11/2026).

Le drapeau `meta["early_exit"]=False` porté par le signal de la C doit couper la
sortie anticipée en live (PaperBroker) ET en pretrain/walk-forward
(backtest._try_exit), sinon les deux divergent. Sans drapeau, le comportement
historique (A/B/ES) est inchangé.
"""
from datetime import datetime, timedelta, timezone

import pandas as pd

import backtest
import strategy
from broker import PaperBroker, Position


class _FakeData:
    provider = "synthetic"

    def __init__(self, df):
        self.df = df

    def get_m5(self, bars):
        return self.df


def _bar(price):
    ts = pd.Timestamp(datetime.now(timezone.utc)).floor("5min")
    return pd.DataFrame({"open": [price], "high": [price + 0.1],
                         "low": [price - 0.1], "close": [price]}, index=[ts])


def _live_position(meta):
    # Ouverte il y a 30 min, le prix n'a pas bougé : MFE ≈ 0.1 / 5 = 0.02R < 0.2R.
    return Position(ticket=1, direction="long", entry=4000.0, volume=0.1,
                    stop_loss=3995.0, take_profit1=4003.5, take_profit2=4009.0,
                    open_time=datetime.now(timezone.utc) - timedelta(minutes=30),
                    meta=meta)


def _broker():
    b = PaperBroker(spread_pips=0.0, slippage_pips=0.0, symbol="XAUUSD")
    b.data = _FakeData(_bar(4000.0))
    return b


def test_live_sortie_anticipee_toujours_active_sans_drapeau():
    info = _broker().update_position(_live_position({}))
    assert info and info["reason"] == "early_exit"


def test_live_strategie_c_pas_de_sortie_anticipee():
    info = _broker().update_position(_live_position({"early_exit": False}))
    assert info is None


def _bt_trade(early_exit):
    t0 = datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc)
    t = {"direction": "long", "entry_time": t0, "entry": 4000.0,
         "stop_loss": 3995.0, "tp1": 4003.5, "tp2": 4009.0, "volume": 0.1,
         "tp1_done": False, "be_after_tp1": strategy.BE_AFTER_TP1,
         "remaining": 0.1, "realised": 0.0, "risk": 5.0, "mae": 0.0, "mfe": 0.0,
         "max_exit_time": t0 + timedelta(minutes=240)}
    if early_exit is not None:
        t["early_exit"] = early_exit
    return t, pd.Timestamp(t0 + timedelta(minutes=30))


def test_backtest_aligne_sur_le_live():
    bar = pd.Series({"open": 4000.0, "high": 4000.1, "low": 3999.9, "close": 4000.0})
    t, ts = _bt_trade(None)
    assert backtest._try_exit(t, bar, ts, 0.0, 100.0)[2] == "early_exit"
    t, ts = _bt_trade(False)
    assert backtest._try_exit(t, bar, ts, 0.0, 100.0) is None


def test_signal_c_porte_le_drapeau():
    src = open(__import__("strategy_sweep").__file__, encoding="utf-8").read()
    assert '"early_exit": False' in src
