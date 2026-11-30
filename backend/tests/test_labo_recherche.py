"""Labo de recherche de la stratégie C : barrières, carnet, coffre.

Les runs sont remplacés par un faux `_run` qui renvoie des trades en R choisis :
on teste ici les RÈGLES du labo, pas la stratégie. Un test séparé vérifie que
les réglages de la C atteignent bien `evaluate_sweep` pendant un pretrain.
"""
import json
import random
from datetime import date

import pandas as pd
import pytest

import labo_recherche as labo


@pytest.fixture
def dossier(tmp_path, monkeypatch):
    monkeypatch.setattr(labo, "DOSSIER", tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({
        "periode_dev": {"debut": "2024-01-01", "fin": "2024-12-31"},
        "coffre": {"debut": "2025-01-01", "fin": "2025-06-30", "ouvert_par": None},
        "n_fenetres": 4, "budget_mensuel": 3, "alpha": 0.05,
    }))
    # Aucun appel réseau : _charger renvoie un cadre vide « réel ».
    idx = pd.date_range("2024-01-01", "2025-06-30", freq="1D")
    df = pd.DataFrame({"close": 1.0}, index=idx)
    df.attrs["provider"] = "test"
    monkeypatch.setattr(labo, "_charger", lambda a, b, s: (df, "test"))
    return tmp_path


def faux_run(r_par_reglages):
    """`_run` qui renvoie, par fenêtre, des trades en R dépendant des réglages."""
    def _run(start, end, extra_overrides=None, **kw):
        cle = json.dumps(extra_overrides or {}, sort_keys=True)
        rs = r_par_reglages[cle](start)
        gains = sum(r for r in rs if r > 0)
        pertes = -sum(r for r in rs if r < 0)
        return {"n_trades": len(rs), "profit_factor": round(gains / pertes, 3) if pertes else 9.9,
                "win_rate": round(sum(r > 0 for r in rs) / len(rs) * 100, 1) if rs else 0.0,
                "trades_log": [{"r_mult": r, "won": r > 0} for r in rs]}
    return _run


def _g(s):
    """Graine stable par fenêtre (hash() change d'un lancement à l'autre)."""
    return int(s.replace("-", "")) % 1000


def serie(n, gagne, gain, perte, graine):
    rng = random.Random(graine)
    return [gain if rng.random() < gagne else -perte for _ in range(n)]


IDEE = dict(titre="TP1 plus loin", source="https://exemple.org/article",
            raisonnement="Le TP1 est atteint trop tôt.", attendu="PF moyen > référence",
            reglages={"TP1_MARGIN_ATR": 0.5})


def test_enregistrer_refuse_plus_de_3_reglages(dossier):
    with pytest.raises(ValueError, match="3 au plus"):
        labo.enregistrer(**{**IDEE, "reglages": {"TP1_MARGIN_ATR": 0.5, "SL_MARGIN_ATR": 0.3,
                                                 "MIN_RR": 1.0, "OB_LOOKBACK_BARS": 8}})


def test_enregistrer_refuse_hors_catalogue_et_hors_bornes(dossier):
    with pytest.raises(ValueError, match="hors catalogue"):
        labo.enregistrer(**{**IDEE, "reglages": {"RSI_M5_LONG_MIN": 50}})
    with pytest.raises(ValueError, match="hors bornes"):
        labo.enregistrer(**{**IDEE, "reglages": {"MIN_RR": 9.0}})


def test_enregistrer_refuse_valeur_actuelle_et_doublon(dossier):
    import strategy_sweep
    with pytest.raises(ValueError, match="déjà cette valeur"):
        labo.enregistrer(**{**IDEE, "reglages": {"TP1_MARGIN_ATR": strategy_sweep.TP1_MARGIN_ATR}})
    labo.enregistrer(**IDEE)
    with pytest.raises(ValueError, match="déjà au carnet"):
        labo.enregistrer(**IDEE)


def test_enregistrer_refuse_idee_sans_source(dossier):
    with pytest.raises(ValueError, match="source"):
        labo.enregistrer(**{**IDEE, "source": "  "})


def test_idee_modifiee_apres_enregistrement_refusee(dossier):
    h = labo.enregistrer(**IDEE)
    carnet = labo.lire_carnet()
    carnet["hypotheses"][0]["attendu"] = "réécrit après coup"
    labo.ecrire_carnet(carnet)
    with pytest.raises(ValueError, match="modifiée"):
        labo.tester(h["id"], _run=faux_run({}))


def test_bonne_idee_devient_candidate(dossier):
    run = faux_run({
        "{}": lambda s: serie(60, 0.45, 1.0, 1.0, _g(s)),
        json.dumps({"TP1_MARGIN_ATR": 0.5}): lambda s: serie(200, 0.62, 1.2, 1.0, _g(s) + 7),
    })
    h = labo.enregistrer(**IDEE)
    out = labo.tester(h["id"], _run=run, _jour=date(2026, 11, 30))
    assert out["statut"] == "candidate", out["jugement"]["motifs_refus"]
    assert out["jugement"]["barre_t"] == pytest.approx(1.645, abs=0.01)


def test_idee_neutre_rejetee_avec_motifs(dossier):
    meme = lambda s: serie(60, 0.45, 1.0, 1.0, _g(s))
    run = faux_run({"{}": meme, json.dumps({"TP1_MARGIN_ATR": 0.5}): meme})
    h = labo.enregistrer(**IDEE)
    out = labo.tester(h["id"], _run=run, _jour=date(2026, 11, 30))
    assert out["statut"] == "rejetee"
    assert any("pas meilleur" in m for m in out["jugement"]["motifs_refus"])


def test_une_idee_ne_se_teste_qu_une_fois(dossier):
    meme = lambda s: serie(40, 0.5, 1.0, 1.0, 1)
    run = faux_run({"{}": meme, json.dumps({"TP1_MARGIN_ATR": 0.5}): meme})
    h = labo.enregistrer(**IDEE)
    labo.tester(h["id"], _run=run, _jour=date(2026, 11, 30))
    with pytest.raises(ValueError, match="qu'une fois"):
        labo.tester(h["id"], _run=run, _jour=date(2026, 11, 30))


def test_budget_mensuel(dossier):
    meme = lambda s: serie(40, 0.5, 1.0, 1.0, 1)
    runs = {"{}": meme}
    for v in (0.3, 0.4, 0.5, 0.6):
        runs[json.dumps({"TP1_MARGIN_ATR": v})] = meme
    for v in (0.3, 0.4, 0.5):
        h = labo.enregistrer(**{**IDEE, "reglages": {"TP1_MARGIN_ATR": v}})
        labo.tester(h["id"], _run=faux_run(runs), _jour=date(2026, 11, 30))
    h = labo.enregistrer(**{**IDEE, "reglages": {"TP1_MARGIN_ATR": 0.6}})
    with pytest.raises(RuntimeError, match="Budget"):
        labo.tester(h["id"], _run=faux_run(runs), _jour=date(2026, 11, 30))


def test_barre_monte_avec_le_nombre_d_essais():
    assert labo.seuil_bonferroni(1, 0.05) < labo.seuil_bonferroni(10, 0.05) < labo.seuil_bonferroni(20, 0.05)
    assert labo.seuil_bonferroni(10, 0.05) == pytest.approx(2.576, abs=0.01)


def test_hasard_detecte_un_filtre_qui_ne_selectionne_rien():
    rng = random.Random(3)
    ref = [rng.choice([1.0, -1.0]) for _ in range(400)]
    # Sous-ensemble pris au hasard : le hasard fait aussi bien très souvent.
    assert labo.test_hasard(random.Random(9).sample(ref, 100), ref) > 0.05
    # Ne garder que les gagnants : aucun tirage au hasard ne fait aussi bien.
    assert labo.test_hasard([r for r in ref if r > 0][:100], ref) == 0.0
    # Même nombre de trades : le test ne s'applique pas.
    assert labo.test_hasard(ref, ref) is None


def test_coffre_une_seule_fois_et_reserve_aux_candidates(dossier):
    run = faux_run({
        "{}": lambda s: serie(60, 0.45, 1.0, 1.0, _g(s)),
        json.dumps({"TP1_MARGIN_ATR": 0.5}): lambda s: serie(200, 0.62, 1.2, 1.0, _g(s) + 7),
    })
    h = labo.enregistrer(**IDEE)
    with pytest.raises(ValueError, match="candidate"):
        labo.ouvrir_coffre(h["id"], _run=run)
    labo.tester(h["id"], _run=run, _jour=date(2026, 11, 30))
    out = labo.ouvrir_coffre(h["id"], _run=run)
    assert out["statut"] in ("validee", "rejetee_au_coffre")
    assert labo.lire_config()["coffre"]["ouvert_par"] == h["id"]
    with pytest.raises(RuntimeError, match="déjà ouvert"):
        labo.ouvrir_coffre(h["id"], _run=run)


def test_donnees_synthetiques_refusees(monkeypatch):
    import backtest
    df = pd.DataFrame({"close": [1.0]})
    df.attrs["provider"] = "synthetic"
    monkeypatch.setattr(backtest, "load_m5_data", lambda *a, **k: df)
    with pytest.raises(RuntimeError, match="synthétiques"):
        labo._charger("2024-01-01", "2024-02-01", False)


def test_reglages_c_atteignent_evaluate_sweep(monkeypatch):
    """Sans correctif, les valeurs par défaut figées à l'import faisaient
    ignorer tout réglage de la C passé au walk-forward."""
    import pretrain
    import strategy_sweep
    vus = []

    def espion(*a, **k):
        vus.append((strategy_sweep.TP1_MARGIN_ATR, strategy_sweep.MIN_RR))
        return None

    monkeypatch.setattr(pretrain, "evaluate_sweep", espion)
    avant = strategy_sweep.TP1_MARGIN_ATR
    pretrain.run_pretrain("2024-01-01", "2024-01-10", strategy_mode="C",
                          extra_overrides={"TP1_MARGIN_ATR": 0.77, "MIN_RR": 1.5},
                          write_to_db=False)
    assert vus and set(vus) == {(0.77, 1.5)}
    assert strategy_sweep.TP1_MARGIN_ATR == avant   # restauré après le run


def test_evaluate_sweep_lit_les_reglages_a_l_appel(monkeypatch):
    import inspect
    import strategy_sweep
    sig = inspect.signature(strategy_sweep.evaluate_sweep)
    for nom in ("tp1_margin_atr", "sl_margin_atr", "h1_setup_max_bars",
                "m15_break_max_bars", "ob_lookback_bars", "min_rr"):
        assert sig.parameters[nom].default is None
