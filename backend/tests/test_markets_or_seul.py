"""Base existante qui tradait l'or, l'EUR/USD et l'ES : au démarrage, il ne
reste que l'or, une seule fois (un réglage refait ensuite à la main tient),
et un trade paper resté ouvert sur un marché coupé est clôturé au lieu de
rester « ouvert » pour toujours."""
import json
import sqlite3

import database as db


def _settings(path):
    con = sqlite3.connect(path)
    row = con.execute("SELECT data FROM settings WHERE id = 1").fetchone()
    con.close()
    return json.loads(row[0])


def _write_settings(path, data):
    con = sqlite3.connect(path)
    con.execute("UPDATE settings SET data = ? WHERE id = 1", (json.dumps(data),))
    con.commit()
    con.close()


def test_existing_base_keeps_only_gold_once(tmp_path, monkeypatch):
    path = str(tmp_path / "t.db")
    monkeypatch.setattr(db, "DB_PATH", path)
    db.init_db()
    data = _settings(path)
    data.pop("_migration_or_seul_c", None)
    data["active_markets"] = ["XAUUSD", "EURUSD", "ES"]
    _write_settings(path, data)

    db.init_db()
    assert _settings(path)["active_markets"] == ["XAUUSD"]

    # Déjà migrée : un choix fait ensuite n'est plus écrasé à chaque démarrage.
    data = _settings(path)
    data["active_markets"] = ["XAUUSD", "EURUSD"]
    _write_settings(path, data)
    db.init_db()
    assert _settings(path)["active_markets"] == ["XAUUSD", "EURUSD"]


def test_new_base_has_only_gold(tmp_path, monkeypatch):
    path = str(tmp_path / "n.db")
    monkeypatch.setattr(db, "DB_PATH", path)
    db.init_db()
    assert _settings(path)["active_markets"] == ["XAUUSD"]


def test_open_paper_trade_on_removed_market_is_closed(tmp_path, monkeypatch):
    import main
    path = str(tmp_path / "o.db")
    monkeypatch.setattr(db, "DB_PATH", path)
    db.init_db()
    tid = db.insert_trade({
        "symbol": "ES", "direction": "long", "session": "RTH",
        "entry_time": "2026-11-30T13:48:22+00:00", "entry_price": 7287.9,
        "stop_loss": 7280.0, "take_profit1": 7295.0, "take_profit2": 7300.0,
        "volume": 1.0, "risk_amount": 10.0, "status": "open", "mode": "paper", "meta": {},
    })
    main.state._restore_open_positions()
    t = [x for x in db.get_recent_trades(limit=10) if x["id"] == tid][0]
    assert t["status"] == "closed"
    assert t["exit_reason"] == "marche_desactive"
    assert t["pnl"] == 0.0
    assert t["exit_price"] == 7287.9
