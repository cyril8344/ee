import React, { useEffect, useRef, useState, useCallback } from "react";
import { createChart, CandlestickSeries, LineSeries, createSeriesMarkers } from "lightweight-charts";
import {
  XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Area, AreaChart,
} from "recharts";

/* ============================================================================
 * XAU/USD Scalping Bot — Dashboard
 * Dark theme, real-time via WebSocket, optimised for scalping.
 * ==========================================================================*/

// Empty API => same-origin: works behind the Vite dev proxy (dev) and the
// nginx reverse-proxy (docker/prod). Set VITE_API_URL to target a remote API.
const API = import.meta?.env?.VITE_API_URL || "";
const WS_URL =
  (API
    ? API.replace(/^http/, "ws")
    : (typeof window !== "undefined"
        ? (window.location.protocol === "https:" ? "wss:" : "ws:") +
          "//" + window.location.host
        : "ws://localhost:8000")) + "/ws";

const COLORS = {
  bg: "#0a0e17",
  panel: "#121826",
  panel2: "#0f1420",
  border: "#1f2937",
  text: "#e5e7eb",
  sub: "#8b95a7",
  green: "#16c784",
  red: "#ea3943",
  grey: "#6b7280",
  blue: "#3b82f6",
  amber: "#f59e0b",
  candleUp: "#16c784",
  candleDown: "#ea3943",
};

// Raison de sortie stockée en base (exit_reason) → libellé court affiché dans
// l'historique des trades, même vocabulaire que le panneau diagnostic pretrain.
const EXIT_REASON_LABELS = {
  tp1: "TP1 (100%)",
  tp1_partial: "TP1 (50%)",
  tp2: "TP2",
  tp2_realtime: "TP2",
  sl: "SL direct",
  sl_realtime: "SL direct",
  sl_after_tp1: "SL après TP1",
  timeout: "Timeout",
  early_exit: "Early exit (15min)",
  emergency_stop: "Stop urgence",
  manual: "Fermé manuellement",
};

/* ----------------------------- helpers ---------------------------------- */
// Converts a UTC ISO string to the browser's local time (e.g. Paris = UTC+2)
const fmtLocalTime = (isoStr, secs = false) => {
  if (!isoStr) return "—";
  try {
    return new Date(isoStr).toLocaleTimeString("fr-FR", {
      hour: "2-digit", minute: "2-digit",
      ...(secs ? { second: "2-digit" } : {}),
    });
  } catch { return (isoStr || "").slice(11, secs ? 19 : 16); }
};

const fmt = (n, d = 2) =>
  n === null || n === undefined || isNaN(n) ? "—" : Number(n).toFixed(d);
// Formats large monetary values with thousands separators
const fmtUSD = (n, d = 0) =>
  n === null || n === undefined || isNaN(n)
    ? "—"
    : Number(n).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const money = (n) =>
  n === null || n === undefined || isNaN(n)
    ? "—"
    : (n >= 0 ? "+" : "") + "$" + Number(n).toFixed(2);

const biasColor = (b) =>
  b === "LONG" ? COLORS.green : b === "SHORT" ? COLORS.red : COLORS.grey;

function useBeep() {
  const ctxRef = useRef(null);
  return useCallback((freq = 660, dur = 0.15) => {
    try {
      if (!ctxRef.current)
        ctxRef.current = new (window.AudioContext || window.webkitAudioContext)();
      const ctx = ctxRef.current;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.frequency.value = freq;
      osc.type = "sine";
      gain.gain.setValueAtTime(0.0001, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.3, ctx.currentTime + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + dur);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + dur);
    } catch (e) {
      /* audio not allowed yet */
    }
  }, []);
}

/* Motifs de blocage de la stratégie C (strategy_sweep.rejet), en français simple.
   Un motif absent de cette liste s'affiche tel quel : jamais de blanc. */
const C_MOTIFS = {
  m5_vide: "pas encore de données de prix",
  d1_court: "pas assez de bougies journalières",
  h1_court: "pas assez de bougies H1",
  m15_court: "pas assez de bougies M15",
  atr_indisponible: "volatilité (ATR) pas encore calculable",
  etape1_pas_de_balayage_d1: "étape 1 : le prix n'a pas encore balayé le plus haut ou le plus bas d'hier",
  etape2_pas_de_bougie_de_reference: "étape 2 : pas encore de bougie H1 de référence après le balayage",
  etape2_pas_de_setup_h1: "étape 2 : pas de configuration H1 valable",
  etape3_pas_de_m15_apres_setup: "étape 3 : attente des bougies M15 après le setup H1",
  etape3_pas_de_cassure: "étape 3 : pas encore de cassure en M15",
  etape3_cassure_trop_ancienne: "étape 3 : la cassure M15 est trop ancienne, attente d'un nouveau setup",
  etape3_pas_d_order_block: "étape 3 : pas d'Order Block M15 exploitable",
  etape3_prix_hors_order_block: "étape 3 : attente du retour du prix dans l'Order Block",
  ob_degenere: "Order Block trop petit pour placer un stop",
  geometrie_incoherente: "niveaux incohérents (stop ou objectif du mauvais côté)",
  risque_nul: "stop trop proche de l'entrée",
  rr_insuffisant: "gain possible trop faible par rapport au risque",
};
const motifC = (m) => (m ? (C_MOTIFS[m] || m.replace(/_/g, " ")) : null);

/* ====================== Stratégie C — étapes en clair ===================== */
// Critères mesurés, jamais de verdict : chaque étape dit si elle est remplie et
// à quel niveau ; la première qui ne l'est pas porte son motif tel que la
// stratégie le renvoie.
function SweepSteps({ t }) {
  const f = (x) => (x == null ? "—" : Number(x).toFixed(2));
  const hm = (iso) => iso ? new Date(iso).toLocaleString("fr-FR", { day: "2-digit", month: "2-digit",
    hour: "2-digit", minute: "2-digit", timeZone: "Europe/Paris" }) : "";
  const sens = t.etape1?.sens === "bullish" ? "achat" : t.etape1?.sens === "bearish" ? "vente" : null;
  const steps = [
    ["1 · Balayage Daily", t.etape1, t.etape1 && `${sens} — niveau ${f(t.etape1.niveau_balaye)} (PDH ${f(t.pdh)} · PDL ${f(t.pdl)})`],
    ["2 · Setup H1", t.etape2, t.etape2 && `bougie ${hm(t.etape2.bougie_h1)} — niveau ${f(t.etape2.niveau_h1)}, cible ${f(t.etape2.extreme_h1)}`],
    ["3a · Cassure M15", t.cassure_m15, t.cassure_m15 && hm(t.cassure_m15)],
    ["3b · Order Block", t.order_block, t.order_block && `${f(t.order_block.bas)} – ${f(t.order_block.haut)} · prix ${f(t.prix)}`],
    ["Niveaux", t.niveaux, t.niveaux && `entrée ${f(t.niveaux.entree)} · SL ${f(t.niveaux.sl)} · TP1 ${f(t.niveaux.tp1)} · TP2 ${f(t.niveaux.tp2)}${t.rr_tp1 != null ? ` · R:R TP1 ${Number(t.rr_tp1).toFixed(2)}` : ""}`],
  ];
  return (
    <div style={{ marginTop: 8, fontSize: 11, color: COLORS.sub, lineHeight: 1.6 }}>
      <div style={{ color: COLORS.amber, fontWeight: 600 }}>Stratégie C — étapes (non validée)</div>
      {steps.map(([label, ok, detail]) => (
        <div key={label}>
          <span style={{ color: ok ? COLORS.green : COLORS.sub }}>{ok ? "✓" : "·"}</span> {label}
          {detail ? <span> : {detail}</span> : null}
        </div>
      ))}
      <div>
        {t.signal
          ? <span style={{ color: COLORS.amber }}>Toutes les étapes sont remplies sur la dernière bougie.</span>
          : <span>En attente : {motifC(t.bloque_a) || "—"}</span>}
      </div>
    </div>
  );
}

/* ============================= TradingView chart ========================== */
const getChartH = () => (typeof window !== "undefined" && window.innerWidth <= 768 ? 240 : 480);

function TvChart({ candles, markers, levels, orderBlocks, position, symbol, livePrice, sweepC, hideEma }) {
  const containerRef = useRef(null);
  const chartRef = useRef(null);
  const seriesRef = useRef({});
  const srLinesRef = useRef([]);
  const obLinesRef = useRef([]);
  const posLinesRef = useRef([]);
  const sweepLinesRef = useRef([]);
  const markersPluginRef = useRef(null);
  const lastCandleRef = useRef(null);
  const isForex = symbol === "EURUSD";
  const [chartH, setChartH] = useState(getChartH);

  const toUnix = (iso) => Math.floor(new Date(iso).getTime() / 1000);

  // Create chart instance once
  useEffect(() => {
    if (!containerRef.current) return;
    const chart = createChart(containerRef.current, {
      layout: { background: { color: "#0d1421" }, textColor: "#9598a1" },
      grid: { vertLines: { color: "#1a2540" }, horzLines: { color: "#1a2540" } },
      crosshair: { mode: 1 },
      rightPriceScale: { borderColor: "#1a2540" },
      timeScale: { borderColor: "#1a2540", timeVisible: true, secondsVisible: false },
      localization: {
        timeFormatter: (ts) =>
          new Date(ts * 1000).toLocaleTimeString("fr-FR", {
            hour: "2-digit", minute: "2-digit", timeZone: "Europe/Paris",
          }),
      },
      width: containerRef.current.clientWidth,
      height: getChartH(),
    });
    chartRef.current = chart;

    const priceFormat = { type: "price", precision: isForex ? 5 : 2, minMove: isForex ? 0.00001 : 0.01 };

    seriesRef.current.candle = chart.addSeries(CandlestickSeries, {
      upColor: "#16c784", downColor: "#ea3943",
      borderUpColor: "#16c784", borderDownColor: "#ea3943",
      wickUpColor: "#16c784", wickDownColor: "#ea3943",
      priceFormat,
    });
    seriesRef.current.ema9 = chart.addSeries(LineSeries, {
      color: "#f59e0b", lineWidth: 1, lastValueVisible: false, priceLineVisible: false,
    });
    seriesRef.current.ema21 = chart.addSeries(LineSeries, {
      color: "#3b82f6", lineWidth: 1, lastValueVisible: false, priceLineVisible: false,
    });
    seriesRef.current.ema200 = chart.addSeries(LineSeries, {
      color: "#c084fc", lineWidth: 1.5, lastValueVisible: false, priceLineVisible: false,
    });

    const obs = new ResizeObserver(() => {
      if (containerRef.current) chart.applyOptions({ width: containerRef.current.clientWidth });
    });
    obs.observe(containerRef.current);

    const onWinResize = () => {
      const h = getChartH();
      setChartH(h);
      chart.applyOptions({ height: h });
    };
    window.addEventListener("resize", onWinResize);

    return () => {
      obs.disconnect();
      window.removeEventListener("resize", onWinResize);
      if (markersPluginRef.current) { markersPluginRef.current.detach(); markersPluginRef.current = null; }
      chart.remove();
      chartRef.current = null;
      seriesRef.current = {};
    };
  }, [isForex]);

  // Update candle + EMA data + S/R + markers
  useEffect(() => {
    const s = seriesRef.current;
    if (!s.candle || !candles?.length) return;

    s.candle.setData(candles.map((c) => ({
      time: toUnix(c.time), open: c.open, high: c.high, low: c.low, close: c.close,
    })));
    // Les EMA sont les indicateurs de l'ancienne stratégie A : rien à tracer pour la C.
    s.ema9.setData(hideEma ? [] : candles.map((c) => ({ time: toUnix(c.time), value: c.ema9 })));
    s.ema21.setData(hideEma ? [] : candles.map((c) => ({ time: toUnix(c.time), value: c.ema21 })));
    s.ema200.setData(hideEma ? [] : candles.map((c) => ({ time: toUnix(c.time), value: c.ema200 })));

    // Trade markers
    const marks = [];
    (markers || []).forEach((m) => {
      const t = toUnix(m.time);
      if (m.type === "entry") {
        marks.push({
          time: t,
          position: m.direction === "long" ? "belowBar" : "aboveBar",
          color: m.direction === "long" ? "#16c784" : "#ea3943",
          shape: m.direction === "long" ? "arrowUp" : "arrowDown",
          text: m.direction === "long" ? "L" : "S",
        });
      } else if (m.type === "sweep") {
        // Étapes de la stratégie C (balayage H1, Order Block, cassure M15)
        marks.push({
          time: t,
          position: m.direction === "long" ? "belowBar" : "aboveBar",
          color: "#f0b429", shape: "square", text: m.text,
        });
      } else if (m.type === "exit") {
        marks.push({ time: t, position: "aboveBar", color: "#9598a1", shape: "circle", text: "X" });
      }
    });
    const sorted = marks.sort((a, b) => a.time - b.time);
    if (markersPluginRef.current) {
      markersPluginRef.current.setMarkers(sorted);
    } else {
      markersPluginRef.current = createSeriesMarkers(s.candle, sorted);
    }

    // S/R levels
    srLinesRef.current.forEach((pl) => s.candle.removePriceLine(pl));
    srLinesRef.current = [];
    (levels?.resistance || []).forEach((r) => {
      srLinesRef.current.push(s.candle.createPriceLine({ price: r, color: "#ea394355", lineWidth: 1, lineStyle: 2, axisLabelVisible: false }));
    });
    (levels?.support || []).forEach((sv) => {
      srLinesRef.current.push(s.candle.createPriceLine({ price: sv, color: "#16c78455", lineWidth: 1, lineStyle: 2, axisLabelVisible: false }));
    });

    // Order blocks — 2 price lines per zone (top + bottom)
    obLinesRef.current.forEach((pl) => s.candle.removePriceLine(pl));
    obLinesRef.current = [];
    (orderBlocks || []).forEach((ob) => {
      const color = ob.type === "bullish" ? "#16c784" : "#ea3943";
      obLinesRef.current.push(s.candle.createPriceLine({
        price: ob.high, color: color + "cc", lineWidth: 1, lineStyle: 0,
        axisLabelVisible: false, title: ob.type === "bullish" ? "OB↑" : "OB↓",
      }));
      obLinesRef.current.push(s.candle.createPriceLine({
        price: ob.low, color: color + "66", lineWidth: 1, lineStyle: 1,
        axisLabelVisible: false,
      }));
    });

    chartRef.current?.timeScale().scrollToRealTime();
    if (candles?.length) lastCandleRef.current = candles[candles.length - 1];
  }, [candles, markers, levels, orderBlocks, hideEma]);

  // Anime la bougie courante avec le prix temps réel (WebSocket, ~2s).
  // Utilise toujours le timestamp du bar M5 courant (floor à 5 min) pour
  // ne pas animer une vieille bougie si les données OHLCV sont périmées.
  useEffect(() => {
    const s = seriesRef.current;
    const base = lastCandleRef.current;
    if (!s.candle || !base || !livePrice) return;
    const nowFloor5 = Math.floor(Date.now() / (5 * 60 * 1000)) * (5 * 60);
    const baseTime = toUnix(base.time);
    const liveTime = Math.max(baseTime, nowFloor5);
    const isNewBar = liveTime > baseTime;
    s.candle.update({
      time: liveTime,
      open: isNewBar ? livePrice : base.open,
      high: isNewBar ? livePrice : Math.max(base.high, livePrice),
      low: isNewBar ? livePrice : Math.min(base.low, livePrice),
      close: livePrice,
    });
  }, [livePrice]);

  // Stratégie C : niveaux calculés par strategy_sweep.evaluate_sweep (la même
  // fonction que la boucle live). PDH/PDL, niveau balayé et extrême H1 dès
  // qu'ils existent ; entrée/SL/TP seulement si toutes les étapes sont remplies
  // et qu'aucune position n'est ouverte (sinon ce sont celles de la position).
  useEffect(() => {
    const s = seriesRef.current;
    if (!s.candle) return;
    sweepLinesRef.current.forEach((pl) => s.candle.removePriceLine(pl));
    sweepLinesRef.current = [];
    if (!sweepC) return;
    const add = (price, color, title, lineStyle = 2) => {
      if (price == null || !isFinite(price)) return;
      sweepLinesRef.current.push(s.candle.createPriceLine({
        price, color, lineWidth: 1, lineStyle, axisLabelVisible: true, title,
      }));
    };
    add(sweepC.pdh, "#9598a1", "PDH", 1);
    add(sweepC.pdl, "#9598a1", "PDL", 1);
    const bull = sweepC.etape1?.sens === "bullish";
    if (sweepC.etape2) {
      add(sweepC.etape2.niveau_h1, "#f0b429", "Niveau H1 balayé", 2);
      add(sweepC.etape2.extreme_h1, "#f0b42988", bull ? "Plus haut H1" : "Plus bas H1", 3);
    }
    if (sweepC.niveaux && !position) {
      add(sweepC.niveaux.entree, "#f0b429", "C entrée", 0);
      add(sweepC.niveaux.sl, "#ea3943", "C SL", 0);
      add(sweepC.niveaux.tp1, "#16c784", "C TP1", 0);
      add(sweepC.niveaux.tp2, "#16c784aa", "C TP2", 1);
    }
  }, [sweepC, position]);

  // Position SL / TP lines
  useEffect(() => {
    const s = seriesRef.current;
    if (!s.candle) return;
    posLinesRef.current.forEach((pl) => s.candle.removePriceLine(pl));
    posLinesRef.current = [];
    if (position) {
      const add = (price, color, title, lineStyle = 0) => {
        if (!price) return;
        posLinesRef.current.push(s.candle.createPriceLine({ price, color, lineWidth: 1, lineStyle, axisLabelVisible: true, title }));
      };
      add(position.stop_loss, "#ea3943", "SL");
      add(position.entry, "#f0b429", "Entrée", 2);
      if (!position.tp1_done) add(position.take_profit1, "#16c784", "TP1");
      add(position.take_profit2, "#16c784", "TP2", 1);
    }
  }, [position]);

  return (
    <div style={{ position: "relative", height: chartH, borderRadius: 8, overflow: "hidden" }}>
      <div ref={containerRef} style={{ height: "100%", background: "#0d1421" }} />
      {!candles?.length && (
        <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center",
          justifyContent: "center", color: COLORS.sub, fontSize: 14, background: "#0d1421" }}>
          Chargement du graphique…
        </div>
      )}
    </div>
  );
}



/* ============================ countdown ================================== */
function useCountdown(seconds) {
  const [t, setT] = useState(seconds ?? 0);
  useEffect(() => setT(seconds ?? 0), [seconds]);
  useEffect(() => {
    if (t <= 0) return;
    const id = setInterval(() => setT((x) => Math.max(0, x - 1)), 1000);
    return () => clearInterval(id);
  }, [t > 0]);
  return t;
}
const hms = (s) => {
  if (s == null) return "—";
  const m = Math.floor(s / 60);
  const sec = s % 60;
  return `${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
};

/* ----------------------------- auth helpers ----------------------------- */
function authHeaders() {
  const token = localStorage.getItem("token");
  return token ? { Authorization: `Bearer ${token}` } : {};
}

function logout401(onLogout) {
  localStorage.removeItem("token");
  if (onLogout) onLogout();
  else window.location.reload();
}

/* ===================== Test de la stratégie C (walk-forward) ============== */
// Seul outil de test gardé sur le tableau de bord : 4 fenêtres indépendantes sur
// 24 mois, en mode C sur l'or. Aucun réglage de l'ancienne stratégie A n'est
// envoyé. Le critère affiché est celui de CLAUDE.md (PF > 1 dans ≥ 75 % des
// fenêtres ET écart-type < 0.30) : un constat sur les chiffres, pas une promesse.
function WalkForwardC({ onLogout }) {
  const [wf, setWf] = useState(null);
  const [err, setErr] = useState(null);
  const load = () =>
    fetch(`${API}/api/pretrain/walkforward`, { headers: authHeaders() })
      .then((r) => { if (r.status === 401) { logout401(onLogout); throw new Error("401"); } return r.json(); })
      .then(setWf)
      .catch(() => {});
  useEffect(() => { load(); }, []);
  useEffect(() => {
    if (!wf?.running) return;
    const id = setInterval(load, 5000);
    return () => clearInterval(id);
  }, [wf?.running]);

  const lancer = () => {
    setErr(null);
    const end = new Date();
    const start = new Date(end); start.setMonth(start.getMonth() - 24);
    fetch(`${API}/api/pretrain/walkforward`, {
      method: "POST", headers: { ...authHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify({ start: start.toISOString().slice(0, 10), end: end.toISOString().slice(0, 10),
        n_splits: 4, symbol: "XAUUSD", strategy_mode: "C" }),
    })
      .then((r) => r.json())
      .then((d) => { if (d.ok === false) setErr(d.message); load(); })
      .catch(() => setErr("Serveur injoignable"));
  };

  const r = wf?.result;
  const cOk = r && r.is_robust;
  return (
    <div className="dashboard-panel section-gap" style={{ ...panel(), marginTop: 14 }}>
      <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap", marginBottom: 8 }}>
        <h3 style={{ margin: 0, fontSize: 14 }}>Tester la stratégie C</h3>
        <span style={{ fontSize: 11, color: COLORS.sub }}>walk-forward · 4 fenêtres sur 24 mois · or</span>
        <button onClick={lancer} disabled={!!wf?.running}
          style={{ ...tabBtn(false), marginLeft: "auto", borderColor: COLORS.amber, color: COLORS.amber, fontWeight: 600 }}>
          {wf?.running ? `⏳ en cours… fenêtre ${wf.window ?? 0}/${wf.n_splits ?? 4}` : "Lancer le test"}
        </button>
      </div>
      <div style={{ fontSize: 11, color: COLORS.sub, marginBottom: 8 }}>
        Rejoue la stratégie C sur l'historique, en 4 périodes séparées. Plusieurs minutes ; le bot continue de tourner pendant ce temps.
      </div>
      {err && <div style={{ fontSize: 12, color: COLORS.red }}>{err}</div>}
      {wf?.error && <div style={{ fontSize: 12, color: COLORS.red }}>Erreur : {wf.error}</div>}
      {r && (
        <>
          <table style={{ width: "100%", fontSize: 12, borderCollapse: "collapse", marginBottom: 8 }}>
            <thead>
              <tr style={{ color: COLORS.sub, textAlign: "left" }}>
                <th>Période</th><th>Trades</th><th>Gagnants</th><th>Profit factor</th><th>Résultat</th>
              </tr>
            </thead>
            <tbody>
              {(r.windows || []).map((w) => (
                <tr key={w.window} style={{ borderTop: `1px solid ${COLORS.border}` }}>
                  <td>{w.period}</td>
                  {w.error ? <td colSpan={4} style={{ color: COLORS.red }}>{w.error}</td> : (<>
                    <td>{w.n_trades}</td>
                    <td>{w.win_rate != null ? `${(Number(w.win_rate) * 100).toFixed(0)} %` : "—"}</td>
                    <td style={{ color: w.profit_factor > 1 ? COLORS.green : COLORS.red, fontWeight: 600 }}>{fmt(w.profit_factor, 2)}</td>
                    <td style={{ color: (w.net_pnl ?? 0) >= 0 ? COLORS.green : COLORS.red }}>{money(w.net_pnl)}</td>
                  </>)}
                </tr>
              ))}
            </tbody>
          </table>
          <div style={{ fontSize: 12 }}>
            PF moyen <b>{fmt(r.avg_pf, 2)}</b> · fenêtres gagnantes <b>{fmt(r.pct_profitable, 0)} %</b> · écart-type <b>{fmt(r.std_pf, 2)}</b>
            <span style={{ marginLeft: 10, color: cOk ? COLORS.green : COLORS.amber, fontWeight: 600 }}>
              {cOk ? "✓ critère de robustesse rempli" : "✗ critère de robustesse non rempli"}
            </span>
            <div style={{ fontSize: 10, color: COLORS.sub, marginTop: 4 }}>
              Critère : PF &gt; 1 dans au moins 75 % des fenêtres et écart-type &lt; 0,30 (fenêtres de moins de 5 trades ignorées).
            </div>
          </div>
        </>
      )}
    </div>
  );
}

/* ============================ Dashboard ================================== */
export default function Dashboard({ onLogout, onNavigateES, lockMarket, onNavigateOtherMarket }) {
  const [activeMarket, setActiveMarket] = useState(lockMarket || "XAUUSD");
  const [state, setState] = useState(null);
  const [chart, setChart] = useState(null);
  const [tf, setTf] = useState("M5");
  const [trades, setTrades] = useState({ trades: [], equity_curve: [] });
  const [tradesScope, setTradesScope] = useState("today");
  const [tradesSymbol, setTradesSymbol] = useState(lockMarket || "ALL");
  const [cleanupLoading, setCleanupLoading] = useState(false);
  const [cleanupResult, setCleanupResult] = useState(null);
  const [blockedHours, setBlockedHours] = useState([]);
  const [deletingTrade, setDeletingTrade] = useState(null);
  const [connected, setConnected] = useState(false);
  const [newsFeed, setNewsFeed] = useState(null);
  const [settingsEdit, setSettingsEdit] = useState(false);
  const [settingsDraft, setSettingsDraft] = useState({});
  const [settingsSaving, setSettingsSaving] = useState(false);
  const beep = useBeep();
  const lastAlertTs = useRef(null);

  const pendingSettingsRef = useRef(null);

  /* WebSocket live state */
  useEffect(() => {
    let ws;
    let retry;
    const connect = () => {
      ws = new WebSocket(WS_URL);
      ws.onopen = () => setConnected(true);
      ws.onclose = () => {
        setConnected(false);
        retry = setTimeout(connect, 3000);
      };
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "state") {
            const pending = pendingSettingsRef.current;
            if (pending && Date.now() < pending.until) {
              setState({ ...msg.data, settings: pending.settings });
            } else {
              pendingSettingsRef.current = null;
              setState(msg.data);
            }
          }
        } catch (e) {}
      };
    };
    connect();
    return () => {
      clearTimeout(retry);
      if (ws) ws.close();
    };
  }, []);

  /* Alert sounds on new entry/exit */
  useEffect(() => {
    const alerts = state?.alerts || [];
    if (alerts.length === 0) return;
    const latest = alerts[alerts.length - 1];
    if (latest.ts !== lastAlertTs.current) {
      if (lastAlertTs.current !== null) {
        if (latest.kind === "entry") beep(720, 0.18);
        else if (latest.kind === "exit") beep(440, 0.22);
        else if (latest.kind === "danger") beep(220, 0.4);
      }
      lastAlertTs.current = latest.ts;
    }
  }, [state, beep]);

  const mkt = state?.markets?.[activeMarket] || {};

  /* Replay SMC : on n'interroge que tant qu'il tourne. Un replay terminé ne
     change plus, donc continuer à le sonder serait du bruit réseau pur. */

  /* Chart polling */
  useEffect(() => {
    let active = true;
    const load = () =>
      fetch(`${API}/api/chart?tf=${tf}&symbol=${activeMarket}`, {
        headers: authHeaders(),
      })
        .then((r) => { if (r.status === 401) { logout401(onLogout); throw new Error("401"); } return r.json(); })
        .then((d) => active && setChart(d))
        .catch(() => {});
    load();
    const id = setInterval(load, 15000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, [tf, activeMarket]);

  /* Trades polling */
  useEffect(() => {
    let active = true;
    const load = () =>
      fetch(`${API}/api/trades?scope=${tradesScope}`, { headers: authHeaders() })
        .then((r) => { if (r.status === 401) { logout401(onLogout); throw new Error("401"); } return r.json(); })
        .then((d) => active && setTrades(d))
        .catch(() => {});
    load();
    const id = setInterval(load, 10000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, [tradesScope]);



  /* Heures bloquées — par instrument (sync depuis state WebSocket) */
  useEffect(() => {
    const bh = state?.markets?.[activeMarket]?.inst_settings?.bad_hours_cet;
    if (Array.isArray(bh)) setBlockedHours(bh);
  }, [activeMarket, state?.markets?.[activeMarket]?.inst_settings?.bad_hours_cet?.length]);

  const handleToggleHour = (h) => {
    fetch(`${API}/api/instrument/${activeMarket}/blocked-hours/${h}`, { method: "POST", headers: authHeaders() })
      .catch(() => {});
  };


  /* Suppression manuelle d'un trade */
  const handleDeleteTrade = (id) => {
    if (!window.confirm(`Supprimer le trade #${id} de l'historique ?`)) return;
    setDeletingTrade(id);
    fetch(`${API}/api/trades/${id}`, { method: "DELETE", headers: authHeaders() })
      .then(() => {
        setTrades((prev) => ({ ...prev, trades: prev.trades.filter((t) => t.id !== id) }));
        setDeletingTrade(null);
      })
      .catch(() => setDeletingTrade(null));
  };

  /* Reset complet de l'historique */
  const handleResetHistory = () => {
    if (!window.confirm("⚠️ Supprimer TOUT l'historique des trades et remettre les stats à zéro ?\n\nCette action est IRRÉVERSIBLE.")) return;
    if (!window.confirm("Confirmation finale : supprimer tous les trades ?")) return;
    fetch(`${API}/api/admin/reset-history`, { method: "POST", headers: authHeaders() })
      .then((r) => r.json())
      .then((d) => alert(`✅ ${d.deleted} trade(s) supprimé(s). Historique remis à zéro.`))
      .catch(() => alert("Erreur lors du reset."));
  };

  /* Nettoyage doublons */
  const handleCleanupDuplicates = () => {
    if (!window.confirm("Supprimer tous les trades en double (même entrée, même minute) ? Cette action est irréversible.")) return;
    setCleanupLoading(true);
    setCleanupResult(null);
    fetch(`${API}/api/admin/cleanup-duplicates`, { method: "POST", headers: authHeaders() })
      .then((r) => r.json())
      .then((d) => { setCleanupResult(d); setCleanupLoading(false); })
      .catch(() => setCleanupLoading(false));
  };

  /* Reset compteur trades du jour */
  const handleResetDaily = () => {
    fetch(`${API}/api/risk/reset-daily`, { method: "POST", headers: authHeaders() })
      .then((r) => r.json())
      .catch(() => {});
  };


















  /* Finnhub news-feed polling — every 2 minutes */
  useEffect(() => {
    let active = true;
    const load = () =>
      fetch(`${API}/api/news-feed`, { headers: authHeaders() })
        .then((r) => { if (r.status === 401) { logout401(onLogout); throw new Error("401"); } return r.json(); })
        .then((d) => active && setNewsFeed(d))
        .catch(() => {});
    load();
    const id = setInterval(load, 120000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, []);



  const openSettingsEdit = () => {
    setSettingsDraft({
      capital: state?.risk?.capital ?? "",
      risk_per_trade_pct: state?.risk?.risk_per_trade_pct ?? "",
      daily_stop_pct: state?.risk?.daily_stop_pct ?? "",
      max_trades_per_day: state?.risk?.max_trades_per_day ?? "",
    });
    setSettingsEdit(true);
  };

  const saveSettings = () => {
    const capital = parseFloat(settingsDraft.capital);
    const riskPct = parseFloat(settingsDraft.risk_per_trade_pct);
    const stopPct = parseFloat(settingsDraft.daily_stop_pct);
    const maxTrades = parseInt(settingsDraft.max_trades_per_day, 10);
    if ([capital, riskPct, stopPct].some(v => isNaN(v) || v <= 0) || isNaN(maxTrades) || maxTrades < 1) {
      alert("Valeurs invalides — vérifie que tous les champs sont remplis avec des nombres positifs.");
      return;
    }
    const payload = {
      capital,
      risk_per_trade_pct: riskPct,
      daily_stop_pct: stopPct,
      max_trades_per_day: maxTrades,
      confirm_risk_change: true,
    };
    setSettingsSaving(true);
    fetch(`${API}/api/settings`, {
      method: "POST",
      headers: { ...authHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
      .then((r) => r.json())
      .then(() => { setSettingsEdit(false); })
      .catch(() => alert("Erreur lors de la sauvegarde"))
      .finally(() => setSettingsSaving(false));
  };

  const pos = mkt.position;
  // Stratégie active du marché affiché (renvoyée par le backend). Repli sur la
  // trace C du graphique tant que l'état n'est pas encore arrivé.
  const isC = (mkt.strategy || (chart?.sweep_c ? "C" : null)) === "C";
  const remaining = useCountdown(pos?.remaining_seconds);
  const newsCountdown = useCountdown(state?.news?.next_event_countdown_sec);

  const [telegramMsg, setTelegramMsg] = useState(null);
  const testTelegram = () => {
    setTelegramMsg("…");
    fetch(`${API}/api/telegram/test`, { method: "POST", headers: authHeaders() })
      .then((r) => { if (r.status === 401) { logout401(onLogout); throw new Error("401"); } return r.json(); })
      .then((d) => setTelegramMsg(d.ok ? "✓ message envoyé, regarde ton téléphone" : `✗ ${d.error}`))
      .catch((e) => setTelegramMsg(`✗ ${e.message || "erreur"}`));
  };

  const closeNow = () =>
    fetch(`${API}/api/close?symbol=${activeMarket}`, {
      method: "POST",
      headers: authHeaders(),
    }).then((r) => { if (r.status === 401) logout401(onLogout); });

  const toggleBot = () =>
    fetch(`${API}/api/instrument/${activeMarket}/toggle`, {
      method: "POST",
      headers: authHeaders(),
    }).then((r) => { if (r.status === 401) logout401(onLogout); });

  const sessionFilterOn = state?.settings?.session_filter !== false;
  const toggle247 = () => {
    fetch(`${API}/api/settings`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ session_filter: sessionFilterOn ? false : true }),
    }).then((r) => { if (r.status === 401) logout401(onLogout); });
  };

  // Strategy is fixed per symbol — EURUSD always uses B (ICT), others use A (EMA)
  // Doit suivre MARKET_CONFIG[...]["default_strategy"] côté backend : l'or tourne
  // en C en live. Laisser "A" ici faisait lancer pretrain et walk-forward sur la
  // stratégie A depuis le dashboard, pendant que le live tournait en C.
  const strategyMode = activeMarket === "EURUSD" ? "B" : "C";


  const switchLive = () => {
    if (state?.mode === "live") {
      fetch(`${API}/api/mode`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({ mode: "paper" }),
      }).then((r) => { if (r.status === 401) logout401(onLogout); });
      return;
    }
    if (!window.confirm("⚠️ Passer en mode LIVE (argent réel) ?")) return;
    if (!window.confirm("CONFIRMATION FINALE : exécuter de vrais ordres ?")) return;
    fetch(`${API}/api/mode`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ mode: "live", confirm: true, confirm_again: true }),
    }).then((r) => { if (r.status === 401) logout401(onLogout); });
  };


  const statusColor =
    state?.bot_status === "ACTIF" ? COLORS.green
      : state?.bot_status === "BLOQUE" ? COLORS.red : COLORS.amber;

  return (
    <div className="dashboard-root" style={{ background: COLORS.bg, minHeight: "100vh", color: COLORS.text,
      fontFamily: "'Inter', system-ui, sans-serif", padding: 16 }}>

      {/* ===== loading screen when no data yet ===== */}
      {!state && (
        <div style={{ position: "fixed", inset: 0, background: COLORS.bg,
          display: "flex", flexDirection: "column", alignItems: "center",
          justifyContent: "center", gap: 16, zIndex: 10 }}>
          <div style={{ fontSize: 36 }}>🟡</div>
          <div style={{ fontSize: 18, color: COLORS.text }}>Scalping Bot</div>
          <div style={{ fontSize: 13, color: connected ? COLORS.amber : COLORS.red }}>
            {connected ? "⏳ Connexion établie, chargement des données…" : "⏳ Connexion au serveur…"}
          </div>
          <div style={{ fontSize: 11, color: COLORS.sub }}>
            {connected ? "Le backend calcule les indicateurs (peut prendre 10-20 s)" : "Reconnexion dans 3 s…"}
          </div>
        </div>
      )}

      {/* ===== header / tabs ===== */}
      <div className="header-bar" style={{ display: "flex", alignItems: "center", gap: 16, marginBottom: 16, flexWrap: "wrap" }}>
        <h1 style={{ fontSize: 20, margin: 0, letterSpacing: 0.5 }}>
          🟡 <span style={{ color: COLORS.sub, fontWeight: 400 }}>Scalping Bot</span>
        </h1>
        <span style={{ fontSize: 12, color: connected ? COLORS.green : COLORS.red }}>
          ● {connected ? "connecté" : "déconnecté"}
        </span>
        <span style={{ fontSize: 12, color: state?.realtime?.connected ? COLORS.green : COLORS.grey }}>
          {state?.realtime?.connected ? "⚡ Temps réel" : "○ Polling"}
        </span>
        <span style={{ fontSize: 12, padding: "2px 8px", borderRadius: 4,
          background: state?.mode === "live" ? COLORS.red : COLORS.border,
          color: state?.mode === "live" ? "#fff" : COLORS.sub }}>
          {state?.mode === "live" ? "LIVE" : "PAPER"}
        </span>
        {state && (
          <span style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 6,
            color: state.telegram ? COLORS.green : COLORS.amber }}
            title={state.telegram ? "Une alerte Telegram part à chaque ouverture et fermeture de trade"
              : "Remplis TELEGRAM_BOT_TOKEN et TELEGRAM_CHAT_ID dans le fichier .env du bot, puis relance-le"}>
            {state.telegram ? "✈ Telegram actif" : "✈ Telegram non configuré"}
            <button onClick={testTelegram} disabled={telegramMsg === "…"}
              style={{ fontSize: 11, padding: "1px 6px", background: "transparent", cursor: "pointer",
                border: `1px solid ${COLORS.border}`, color: COLORS.sub, borderRadius: 3 }}>
              Tester
            </button>
            {telegramMsg && telegramMsg !== "…" && (
              <span style={{ color: telegramMsg.startsWith("✓") ? COLORS.green : COLORS.red }}>{telegramMsg}</span>
            )}
          </span>
        )}
        <div className="header-tabs" style={{ marginLeft: "auto", display: "flex", gap: 8 }}>
          {(lockMarket ? [lockMarket] : Object.keys(state?.markets || { XAUUSD: 1 })).map((sym) => (
            <button key={sym} onClick={() => { if (!lockMarket) setActiveMarket(sym); }}
              style={tabBtn(activeMarket === sym)} disabled={!!lockMarket}>
              {sym === "XAUUSD" ? "XAU/USD" : sym === "EURUSD" ? "EUR/USD" : sym === "XAGUSD" ? "XAG/USD" : sym}
            </button>
          ))}
          <div style={{ width: 1, background: COLORS.border, margin: "0 4px" }} />
          {onNavigateES && (
            <button
              onClick={onNavigateES}
              style={{
                background: "transparent",
                color: COLORS.blue,
                border: `1px solid ${COLORS.blue}`,
                borderRadius: 6,
                padding: "6px 14px",
                fontSize: 13,
                cursor: "pointer",
                fontWeight: 600,
              }}
              title="Dashboard ES (S&P 500)"
            >
              ES →
            </button>
          )}
          {onNavigateOtherMarket && (
            <button
              onClick={onNavigateOtherMarket}
              style={{
                background: "transparent",
                color: COLORS.amber,
                border: `1px solid ${COLORS.amber}`,
                borderRadius: 6,
                padding: "6px 14px",
                fontSize: 13,
                cursor: "pointer",
                fontWeight: 600,
              }}
              title={lockMarket === "XAUUSD" ? "Dashboard EUR/USD" : "Dashboard XAU/USD"}
            >
              {lockMarket === "XAUUSD" ? "EUR/USD →" : "XAU/USD →"}
            </button>
          )}
          <button
            onClick={() => { localStorage.removeItem("token"); if (onLogout) onLogout(); }}
            style={{
              background: "transparent",
              color: COLORS.sub,
              border: `1px solid ${COLORS.border}`,
              borderRadius: 6,
              padding: "6px 14px",
              fontSize: 13,
              cursor: "pointer",
              fontWeight: 500,
            }}
            title="Déconnexion"
          >
            Déconnexion
          </button>
        </div>
      </div>

      <>
          {/* ===== top band ===== */}
          <div className="stat-grid" style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 12, marginBottom: 14 }}>
            {isC ? (
              <>
                <Stat label="Prix" value={fmt(mkt.price, 2)} color={COLORS.text} big />
                <Stat label="Trade en cours"
                  value={pos ? (pos.direction === "long" ? "▲ ACHAT" : "▼ VENTE") : "aucun"}
                  color={pos ? (pos.direction === "long" ? COLORS.green : COLORS.red) : COLORS.grey} big />
              </>
            ) : (
              <>
                <Stat label="Biais du jour"
                  value={mkt.bias || "—"}
                  color={biasColor(mkt.bias)} big />
                <Stat label="Session"
                  value={mkt.session || "—"}
                  color={mkt.session?.includes("session") ? COLORS.grey : COLORS.blue} />
              </>
            )}
            <Stat label={`P&L ${mkt.name || activeMarket}`}
              value={money(mkt.pnl_today ?? state?.day_pnl)}
              color={(mkt.pnl_today ?? state?.day_pnl ?? 0) >= 0 ? COLORS.green : COLORS.red} />
            <div style={panel()}>
              <div style={{ fontSize: 11, color: COLORS.sub, textTransform: "uppercase", letterSpacing: 0.5 }}>Trades du jour</div>
              <div style={{ display: "flex", alignItems: "center", gap: 6, marginTop: 4 }}>
                <span style={{ fontSize: 18, fontWeight: 700,
                  color: mkt.daily_stopped ? COLORS.red : COLORS.text }}>
                  {mkt.trades_today ?? state?.trades_today ?? 0} / {mkt.inst_settings?.max_trades_per_day ?? state?.max_trades_per_day ?? 4}
                  {mkt.daily_stopped && <span style={{ fontSize: 11, color: COLORS.red, marginLeft: 4 }}>🛑</span>}
                </span>
                <button onClick={handleResetDaily} title="Resynchroniser le compteur depuis la DB"
                  style={{ fontSize: 11, padding: "1px 6px", background: "transparent",
                    border: `1px solid ${COLORS.border}`, color: COLORS.sub, borderRadius: 3, cursor: "pointer" }}>
                  ↺
                </button>
              </div>
            </div>
          </div>

          {/* ===== trades ouverts sur les AUTRES marchés (ES, EUR/USD…) =====
              Cette page ne montre qu'un marché : sans ce bandeau, un trade ES
              ouvert restait invisible ici (seule une ligne dans « Alertes »). */}
          {Object.entries(state?.markets || {})
            .filter(([sym, m]) => sym !== activeMarket && m?.position)
            .map(([sym, m]) => {
              const p = m.position;
              const up = p.direction === "long";
              const go = sym === "ES" ? onNavigateES
                : (sym === "EURUSD" || sym === "XAUUSD") ? onNavigateOtherMarket : null;
              return (
                <div key={sym} style={{ ...panel(), marginBottom: 10, display: "flex", alignItems: "center",
                  gap: 12, flexWrap: "wrap", borderColor: COLORS.amber, borderWidth: 2 }}>
                  <span style={{ fontWeight: 700, color: COLORS.amber }}>⚠ Trade ouvert sur {m.name || sym}</span>
                  <span style={{ color: up ? COLORS.green : COLORS.red, fontWeight: 700 }}>
                    {up ? "▲ ACHAT" : "▼ VENTE"}
                  </span>
                  <span style={{ fontSize: 12, color: COLORS.sub }}>entrée {fmt(p.entry, 2)} · prix {fmt(p.price, 2)}</span>
                  <span style={{ fontWeight: 700, color: (p.unrealised_pnl ?? 0) >= 0 ? COLORS.green : COLORS.red }}>
                    {money(p.unrealised_pnl)}
                  </span>
                  {go && (
                    <button onClick={go} style={{ ...tabBtn(false), marginLeft: "auto", borderColor: COLORS.amber, color: COLORS.amber }}>
                      Voir ce trade →
                    </button>
                  )}
                </div>
              );
            })}

          {/* ===== trade en cours — toujours visible, juste sous le bandeau ===== */}
          {pos ? (() => {
            const cs = activeMarket === "EURUSD" ? 100000 : 100;
            const sign = pos.direction === "long" ? 1 : -1;
            const dp = activeMarket === "EURUSD" ? 5 : 2;
            const color = pos.direction === "long" ? COLORS.green : COLORS.red;
            // TP1 ferme 50 % de la position, TP2 ferme le reste → gains cumulés
            const gainTp1 = sign * (pos.take_profit1 - pos.entry) * (pos.volume * 0.5) * cs;
            const gainTp2 = gainTp1 + sign * (pos.take_profit2 - pos.entry) * (pos.volume * 0.5) * cs;
            const perteSl = sign * (pos.stop_loss - pos.entry) * (pos.remaining || pos.volume) * cs;

            // P&L en temps réel : le tick live (mkt.price) arrive toutes les ~2 s,
            // l'état complet seulement à chaque tour de boucle.
            const liveP = mkt.price || pos.price || pos.entry;
            const livePnl = pos.unrealised_pnl + (liveP - (pos.price || pos.entry)) * sign * cs * (pos.remaining || pos.volume);
            const d1 = Math.abs(pos.take_profit1 - pos.entry) || 1e-9;
            const d2 = Math.abs(pos.take_profit2 - pos.entry) || 1e-9;
            const liveProg1 = pos.tp1_done ? 1.0 : Math.max(-1, Math.min(1.5, sign * (liveP - pos.entry) / d1));
            const liveProg2 = Math.max(-1, Math.min(1.5, sign * (liveP - pos.entry) / d2));

            // Position du prix entre le SL (0 %) et le TP2 (100 %), pour la barre.
            const span = (pos.take_profit2 - pos.stop_loss) || 1e-9;
            const at = (p) => Math.max(0, Math.min(100, ((p - pos.stop_loss) / span) * 100));
            const capMin = pos.max_duration_min ?? Math.round(((pos.age_seconds || 0) + (pos.remaining_seconds || 0)) / 60);
            const ouvert = pos.open_time ? new Date(pos.open_time).toLocaleString("fr-FR", {
              day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit", timeZone: "Europe/Paris" }) : "—";

            return (
              <div className="dashboard-panel" style={{ ...panel(), marginBottom: 14, borderColor: color, borderWidth: 2 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap", marginBottom: 10 }}>
                  <h3 style={{ margin: 0, fontSize: 14 }}>Trade en cours</h3>
                  <span style={{ fontWeight: 700, fontSize: 18, color }}>
                    {pos.direction === "long" ? "▲ ACHAT (LONG)" : "▼ VENTE (SHORT)"}
                  </span>
                  <span style={{ fontSize: 12, color: COLORS.sub }}>
                    {pos.volume} lots · ouvert le {ouvert}
                    {pos.tp1_done && <span style={{ color: COLORS.green, marginLeft: 6 }}>· TP1 encaissé</span>}
                  </span>
                  <span style={{ marginLeft: "auto", fontSize: 26, fontWeight: 800,
                    color: livePnl >= 0 ? COLORS.green : COLORS.red }}>
                    {money(livePnl)}
                  </span>
                </div>

                <div className="stat-grid" style={{ display: "grid", gridTemplateColumns: "repeat(5,1fr)", gap: 8, marginBottom: 12 }}>
                  {[
                    ["Prix actuel", fmt(liveP, dp), COLORS.text],
                    ["Entrée", fmt(pos.entry, dp), COLORS.text],
                    ["Stop (SL)", `${fmt(pos.stop_loss, dp)} · ${money(perteSl)}`, COLORS.red],
                    ["Objectif 1 (TP1)", `${fmt(pos.take_profit1, dp)} · ${money(gainTp1)}`, COLORS.green],
                    ["Objectif 2 (TP2)", `${fmt(pos.take_profit2, dp)} · ${money(gainTp2)}`, COLORS.green],
                  ].map(([k, v, c]) => (
                    <div key={k} style={{ background: "#0a1020", borderRadius: 6, padding: "6px 8px" }}>
                      <div style={{ fontSize: 10, color: COLORS.sub, textTransform: "uppercase" }}>{k}</div>
                      <div style={{ fontSize: 14, fontWeight: 600, color: c }}>{v}</div>
                    </div>
                  ))}
                </div>

                {/* Barre SL → TP2 : où se trouve le prix entre le stop et l'objectif final */}
                <div style={{ position: "relative", height: 14, borderRadius: 7, marginBottom: 18,
                  background: `linear-gradient(to right, ${COLORS.red}55, ${COLORS.border} ${at(pos.entry)}%, ${COLORS.green}55)` }}>
                  {[["SL", pos.stop_loss], ["Entrée", pos.entry], ["TP1", pos.take_profit1], ["TP2", pos.take_profit2]].map(([lbl, p]) => (
                    <div key={lbl} style={{ position: "absolute", left: `${at(p)}%`, top: 0, height: 14, width: 1, background: COLORS.sub }}>
                      <span style={{ position: "absolute", top: 15, left: -14, width: 28, textAlign: "center", fontSize: 9, color: COLORS.sub }}>{lbl}</span>
                    </div>
                  ))}
                  <div title={`Prix ${fmt(liveP, dp)}`} style={{ position: "absolute", left: `calc(${at(liveP)}% - 7px)`, top: 0,
                    width: 14, height: 14, borderRadius: 7, background: "#fff", border: `3px solid ${color}` }} />
                </div>

                <ProgressBar label="TP1 (50 %)" value={liveProg1} done={pos.tp1_done} />
                <ProgressBar label="TP2 (50 %)" value={liveProg2} />

                <div style={{ display: "flex", alignItems: "center", gap: 12, marginTop: 10, flexWrap: "wrap" }}>
                  {pos.risk_amount > 0 && (
                    <span style={{ fontSize: 12, color: COLORS.sub }}>
                      Risqué : <span style={{ color: COLORS.amber }}>${fmtUSD(pos.risk_amount, 2)}</span>
                    </span>
                  )}
                  <span style={{ fontSize: 12, color: remaining < 300 ? COLORS.amber : COLORS.sub }}>
                    ⏱ fermeture automatique dans {hms(remaining)} (durée max {capMin >= 60 ? `${Math.floor(capMin / 60)} h${capMin % 60 ? String(capMin % 60).padStart(2, "0") : ""}` : `${capMin} min`})
                  </span>
                  <button onClick={closeNow} className="btn-action"
                    style={{ ...tabBtn(false), marginLeft: "auto", borderColor: COLORS.red, color: COLORS.red, fontWeight: 700 }}>
                    FERMER MAINTENANT
                  </button>
                </div>
              </div>
            );
          })() : (
            <div className="dashboard-panel" style={{ ...panel(), marginBottom: 14, display: "flex", alignItems: "center", gap: 10 }}>
              <h3 style={{ margin: 0, fontSize: 14 }}>Trade en cours</h3>
              <span style={{ fontSize: 13, color: COLORS.sub }}>Aucun trade ouvert pour le moment.</span>
            </div>
          )}

          <div className="main-layout" style={{ display: "grid", gridTemplateColumns: "1fr 320px", gap: 14 }}>
            {/* ===== main chart ===== */}
            <div className="dashboard-panel" style={panel()}>
              <div style={{ display: "flex", alignItems: "center", marginBottom: 10 }}>
                <h3 style={{ margin: 0, fontSize: 14 }}>Graphique</h3>
                <span style={{ marginLeft: 12, color: COLORS.sub, fontSize: 13 }}>
                  {fmt(mkt.price, activeMarket === "EURUSD" ? 5 : 2)} {activeMarket === "EURUSD" ? "" : "$"}
                </span>
                {mkt.data_provider === "synthetic" && (
                  <span
                    title={mkt.data_errors ? Object.entries(mkt.data_errors).map(([k,v]) => `${k}: ${v}`).join(" | ") : "Données simulées — le bot ne trade pas ce marché"}
                    style={{ marginLeft: 10, padding: "2px 8px", borderRadius: 4, fontSize: 10,
                      fontWeight: 600, background: COLORS.red + "22", color: COLORS.red, cursor: "help" }}>
                    ⚠ DONNÉES SIMULÉES
                  </span>
                )}
                {mkt.data_provider && mkt.data_provider !== "synthetic" && (
                  <span title={`Source: ${mkt.data_provider}`}
                    style={{ marginLeft: 10, padding: "2px 8px", borderRadius: 4, fontSize: 10,
                      fontWeight: 600, background: COLORS.green + "22", color: COLORS.green }}>
                    ● {mkt.data_provider}
                  </span>
                )}
                <div style={{ marginLeft: "auto", display: "flex", gap: 6 }}>
                  {["M5", "M15", "H1"].map((t) => (
                    <button key={t} onClick={() => setTf(t)} style={tabBtn(tf === t, true)}>{t}</button>
                  ))}
                </div>
              </div>
              <TvChart candles={chart?.candles} markers={chart?.markers} levels={isC ? null : chart?.levels}
                orderBlocks={isC ? null : chart?.order_blocks} hideEma={isC} position={pos} symbol={activeMarket}
                livePrice={mkt.price} sweepC={chart?.sweep_c} />
              {chart?.sweep_c && <SweepSteps t={chart.sweep_c} />}
              <div style={{ display: "flex", gap: 16, marginTop: 8, fontSize: 11, color: COLORS.sub, flexWrap: "wrap" }}>
                {!isC && (<>
                  <Legend c={COLORS.amber} t="EMA9" /><Legend c={COLORS.blue} t="EMA21" />
                  <Legend c="#c084fc" t="EMA200" />
                  <Legend c={COLORS.green} t="Support" /><Legend c={COLORS.red} t="Résistance" />
                  <Legend c={COLORS.green + "cc"} t="OB haussier" /><Legend c={COLORS.red + "cc"} t="OB baissier" />
                </>)}
                <span>▲ entrée long · ▼ entrée short · ✕ sortie</span>
              </div>
            </div>

            {/* ===== side panel ===== */}
            <div className="dashboard-panel" style={panel()}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
                <h3 style={{ margin: 0, fontSize: 14 }}>Statut bot</h3>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span style={{ padding: "3px 10px", borderRadius: 4, fontWeight: 600, fontSize: 12,
                    background: statusColor + "22", color: statusColor }}>
                    {state?.bot_status || "—"}
                  </span>
                  {(() => {
                    // Badge dérivé du marché affiché (mkt), pas du toggle strategyMode
                    // du panel Prétrain — celui-ci ne connaît que A/B et affichait donc
                    // "Strat A EMA" même sur l'onglet ES, qui tourne un 3e moteur distinct.
                    const mktStrat = isC ? "C" : mkt.es_conditions ? "ES" : mkt.ict_conditions ? "B" : (mkt.strategy || "?");
                    const mktStratLabel = mktStrat === "C" ? "C Balayage" : mktStrat === "ES" ? "ES OrderFlow" : mktStrat === "B" ? "B ICT" : mktStrat;
                    const mktStratColor = mktStrat === "ES" ? COLORS.green : mktStrat === "B" ? COLORS.blue : COLORS.amber;
                    return (
                      <span style={{ padding: "3px 8px", borderRadius: 4, fontWeight: 700, fontSize: 11,
                        background: mktStratColor + "22", color: mktStratColor,
                        border: `1px solid ${mktStratColor}88`,
                        letterSpacing: "0.5px" }}>
                        Strat {mktStratLabel}
                      </span>
                    );
                  })()}
                  {state?.bot_status === "BLOQUE" && (
                    <button onClick={() => {
                      if (!window.confirm("Réinitialiser la journée ? Les compteurs sont remis à zéro mais l'historique est conservé.")) return;
                      fetch(`${API}/api/reset-day`, { method: "POST", headers: authHeaders() })
                        .then(r => r.json())
                        .then(() => {})
                        .catch(() => alert("Erreur lors de la réinitialisation"));
                    }} style={{ padding: "3px 10px", borderRadius: 4, fontSize: 11, fontWeight: 600,
                      background: "#f59e0b22", color: COLORS.amber, border: `1px solid ${COLORS.amber}`,
                      cursor: "pointer" }}>
                      ↺ Restart
                    </button>
                  )}
                </div>
              </div>
              {state?.bot_status_reason && (
                <div style={{ fontSize: 11, color: statusColor, marginTop: -6, marginBottom: 10 }}>
                  {state.bot_status === "BLOQUE" ? "Pourquoi : " : ""}{state.bot_status_reason}
                </div>
              )}


              {/* risk summary — editable */}
              <div style={{ borderTop: `1px solid ${COLORS.border}`, paddingTop: 10, marginTop: 10, fontSize: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                  <span style={{ fontSize: 11, fontWeight: 600, color: COLORS.sub }}>Paramètres de risque</span>
                  {!settingsEdit && (
                    <button onClick={openSettingsEdit} style={{ background: "none", border: `1px solid ${COLORS.border}`, borderRadius: 4, padding: "1px 7px", color: COLORS.sub, cursor: "pointer", fontSize: 10 }}>
                      ✏ Modifier
                    </button>
                  )}
                </div>
                {settingsEdit ? (
                  <div style={{ fontSize: 11 }}>
                    {[
                      { label: "Capital ($)", key: "capital", min: 100, max: 1000000 },
                      { label: "Risque / trade (%)", key: "risk_per_trade_pct", min: 0.1, max: 20 },
                      { label: "Stop journalier (%)", key: "daily_stop_pct", min: 0.5, max: 50 },
                      { label: "Trades max / jour", key: "max_trades_per_day", min: 1, max: 20 },
                    ].map(({ label, key, min, max }) => (
                      <div key={key} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                        <span style={{ color: COLORS.sub, flex: 1 }}>{label}</span>
                        <input
                          type="number" min={min} max={max} step="any"
                          value={settingsDraft[key] ?? ""}
                          onChange={(e) => setSettingsDraft(d => ({ ...d, [key]: e.target.value }))}
                          style={{ width: 70, background: COLORS.panelbg, border: `1px solid ${COLORS.border}`, borderRadius: 4, color: COLORS.text, padding: "2px 5px", fontSize: 11, textAlign: "right" }}
                        />
                      </div>
                    ))}
                    <div style={{ display: "flex", gap: 6, marginTop: 6 }}>
                      <button onClick={saveSettings} disabled={settingsSaving}
                        style={{ flex: 1, background: COLORS.green, border: "none", borderRadius: 4, color: "#fff", padding: "4px 0", cursor: "pointer", fontSize: 11, opacity: settingsSaving ? 0.6 : 1 }}>
                        {settingsSaving ? "…" : "Sauvegarder"}
                      </button>
                      <button onClick={() => setSettingsEdit(false)}
                        style={{ flex: 1, background: "none", border: `1px solid ${COLORS.border}`, borderRadius: 4, color: COLORS.sub, padding: "4px 0", cursor: "pointer", fontSize: 11 }}>
                        Annuler
                      </button>
                    </div>
                  </div>
                ) : (
                  // mkt.risk : enveloppe isolée par marché (ES a la sienne, voir
                  // main.py::_risk_for) — pour XAU/EUR c'est le même objet que
                  // state.risk donc aucun changement visuel pour ces deux-là.
                  <>
                    <Row k="Capital" v={`$${fmtUSD((mkt.risk ?? state?.risk)?.capital, 2)}`} />
                    <Row k="Risque / trade" v={`${fmt((mkt.risk ?? state?.risk)?.risk_per_trade_pct, 1)}% · $${fmtUSD((mkt.risk ?? state?.risk)?.risk_amount_usd, 2)}`} />
                    <Row k="Stop journalier" v={`-$${fmtUSD((mkt.risk ?? state?.risk)?.daily_loss_limit_usd, 0)}`} />
                    <Row k="Trades max / jour" v={`${(mkt.risk ?? state?.risk)?.max_trades_per_day ?? "—"}`} />
                  </>
                )}
              </div>

              {/* ---- heures bloquées ---- */}
              {/* ES exclu : cette grille est en heure CET (session London/NY) et écrit
                  dans ms.inst_settings.bad_hours_cet, un champ que la boucle live ES
                  ne lit jamais (elle utilise _es_settings.bad_hours_et, en heure ET —
                  voir le panel dédié "ES →"). L'afficher ici serait un contrôle qui a
                  l'air de marcher mais qui est inerte pour ES, et dans le mauvais
                  fuseau horaire en plus — source de confusion, mieux vaut le masquer. */}
              {/* La C ne lit pas cette grille (evaluate_sweep ne reçoit pas bad_hours) :
                  l'afficher serait un réglage inerte. */}
              {!mkt.es_conditions && !isC && (
                <div style={{ background: "#0a1020", borderRadius: 6, padding: "8px 10px", marginBottom: 10 }}>
                  <div style={{ color: COLORS.sub, fontWeight: 600, fontSize: 11, marginBottom: 8 }}>
                    Heures bloquées CET
                    <span style={{ fontWeight: 400, marginLeft: 6 }}>
                      {blockedHours.length === 0 ? "aucune" : blockedHours.map(h => `${h}h`).join(", ")}
                    </span>
                  </div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 3 }}>
                    {Array.from({ length: 24 }, (_, h) => {
                      const isSession = (h >= 8 && h < 12) || (h >= 14 && h < 18);
                      const isBlocked = blockedHours.includes(h);
                      return (
                        <button key={h} onClick={() => handleToggleHour(h)}
                          title={isBlocked ? `Débloquer ${h}h` : `Bloquer ${h}h`}
                          style={{
                            width: 30, height: 24, fontSize: 10, borderRadius: 3, cursor: "pointer",
                            background: isBlocked ? COLORS.red : isSession ? "#1a2a1a" : "#0d1624",
                            color: isBlocked ? "#fff" : isSession ? COLORS.green : COLORS.sub,
                            border: `1px solid ${isBlocked ? COLORS.red : isSession ? COLORS.green : COLORS.border}`,
                            fontWeight: isBlocked ? 700 : 400,
                          }}>
                          {h}
                        </button>
                      );
                    })}
                  </div>
                  <div style={{ fontSize: 9, color: COLORS.sub, marginTop: 5 }}>
                    Vert = session active · Rouge = bloqué · Cliquer pour bloquer/débloquer
                  </div>
                </div>
              )}

              {/* ---- trading conditions checklist ---- */}
              {(mkt.es_conditions || mkt.ict_conditions || mkt.conditions) && (
                <div style={{ background: "#0a1020", borderRadius: 6, padding: "8px 10px", marginBottom: 10, fontSize: 11 }}>
                  {mkt.es_conditions ? (
                    /* ---- Strategy ES (Order Flow) ---- */
                    <>
                      <div style={{ color: COLORS.sub, fontWeight: 600, marginBottom: 6, fontSize: 11 }}>
                        Conditions d'entrée
                        {mkt.es_conditions.blocking_reason ? (
                          <span style={{ marginLeft: 6, color: COLORS.amber, fontWeight: 400 }}>
                            — bloqué: {mkt.es_conditions.blocking_reason.replace(/_/g, " ")}
                          </span>
                        ) : (
                          <span style={{ marginLeft: 6, color: COLORS.green, fontWeight: 400 }}>✓ prêt</span>
                        )}
                      </div>
                      {[
                        { label: `Session (${fmt(mkt.es_conditions.session_open_h, 0)}h${String(mkt.es_conditions.session_open_m ?? 0).padStart(2, "0")}`
                            + `-${fmt(mkt.es_conditions.session_close_h, 0)}h${String(mkt.es_conditions.session_close_m ?? 0).padStart(2, "0")} ET)`,
                          ok: mkt.es_conditions.session_rth,
                          val: mkt.es_conditions.session_rth == null ? "—"
                            : mkt.es_conditions.session_rth
                              ? `✓ (${mkt.es_conditions.session_et_hour}h ET)`
                              : `✗ hors session (${mkt.es_conditions.session_et_hour ?? "—"}h ET)` },
                        { label: "Biais EMA200", ok: mkt.es_conditions.bias !== "NEUTRE", val: mkt.es_conditions.bias },
                        { label: "EMA9/21 aligné", ok: mkt.es_conditions.ema_align_ok,
                          val: mkt.es_conditions.ema_align_ok ? "✓" : "✗" },
                        { label: "RSI M5", ok: true,
                          val: `${fmt(mkt.es_conditions.rsi, 1)} (zone ${mkt.es_conditions.rsi_long_min}-${mkt.es_conditions.rsi_short_max}, quasi permissif)` },
                        { label: "ADX H1", ok: mkt.es_conditions.adx_ok,
                          val: mkt.es_conditions.adx_filter_active
                            ? `${fmt(mkt.es_conditions.adx_h1, 1)} ${mkt.es_conditions.adx_ok ? "✓" : "✗"} (min ${mkt.es_conditions.adx_min})`
                            : `${fmt(mkt.es_conditions.adx_h1, 1)} · désactivé` },
                        { label: "VWAP", ok: mkt.es_conditions.vwap_ok,
                          val: mkt.es_conditions.vwap_filter_active
                            ? (mkt.es_conditions.vwap_ok ? "✓ bon côté" : "✗ mauvais côté")
                            : `${fmt(mkt.es_conditions.vwap, 2)} · désactivé` },
                      ].map(({ label, ok, val }) => (
                        <div key={label} style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
                          <span style={{ color: COLORS.sub }}>{label}</span>
                          <span style={{ color: ok ? COLORS.green : ok === false ? COLORS.red : COLORS.grey, fontWeight: 500 }}>{val}</span>
                        </div>
                      ))}
                    </>
                  ) : mkt.ict_conditions ? (
                    /* ---- Strategy B (ICT / Order Blocks) ---- */
                    <>
                      <div style={{ color: COLORS.sub, fontWeight: 600, marginBottom: 6, fontSize: 11 }}>
                        Conditions d'entrée
                        {mkt.ict_conditions.blocking_reason ? (
                          <span style={{ marginLeft: 6, color: COLORS.amber, fontWeight: 400 }}>
                            — bloqué: {mkt.ict_conditions.blocking_reason.replace(/_/g, " ")}
                          </span>
                        ) : (
                          <span style={{ marginLeft: 6, color: COLORS.green, fontWeight: 400 }}>✓ prêt</span>
                        )}
                      </div>
                      {[
                        { label: "Biais H1", ok: mkt.ict_conditions.h1_bias !== "NEUTRE", val: mkt.ict_conditions.h1_bias || "NEUTRE" },
                        { label: `ADX H1 (≥20)`, ok: mkt.ict_conditions.adx_ok,
                          val: mkt.ict_conditions.adx_h1 != null ? `${mkt.ict_conditions.adx_h1.toFixed(1)} ${mkt.ict_conditions.adx_ok ? "✓" : "✗"}` : "—" },
                        { label: "OBs haussiers", ok: mkt.ict_conditions.ob_count_long > 0,
                          val: `${mkt.ict_conditions.ob_count_long ?? 0} détecté(s)` },
                        { label: "OBs baissiers", ok: mkt.ict_conditions.ob_count_short > 0,
                          val: `${mkt.ict_conditions.ob_count_short ?? 0} détecté(s)` },
                        { label: "Prix dans OB", ok: mkt.ict_conditions.in_ob_zone,
                          val: mkt.ict_conditions.in_ob_zone ? "✓ dans zone" : "✗ hors zone" },
                        { label: "Zone S/R H1", ok: mkt.ict_conditions.sr_active,
                          val: mkt.ict_conditions.sr_active ? `✓ ${mkt.ict_conditions.sr_zone || ""}` : "—" },
                      ].map(({ label, ok, val }) => (
                        <div key={label} style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
                          <span style={{ color: COLORS.sub }}>{label}</span>
                          <span style={{ color: ok ? COLORS.green : ok === false ? COLORS.red : COLORS.grey, fontWeight: 500 }}>{val}</span>
                        </div>
                      ))}
                    </>
                  ) : (
                    /* ---- Stratégie C (balayage D1→H1→M15) ----
                       Ce qu'attend la C, en clair. Deux sources : la boucle de
                       trading (risque, actualités, max trades… → mkt.loop_gate) et
                       la trace de la stratégie (chart.sweep_c.bloque_a). */
                    <>
                      <div style={{ color: COLORS.sub, fontWeight: 600, marginBottom: 6, fontSize: 11 }}>
                        Où en est la stratégie C ?
                      </div>
                      <div style={{ fontSize: 12, lineHeight: 1.5,
                        color: mkt.position ? COLORS.amber : chart?.sweep_c?.signal ? COLORS.green : COLORS.text }}>
                        {mkt.position
                          ? "Un trade est en cours : voir le panneau en haut."
                          : chart?.sweep_c?.signal
                            ? "Toutes les étapes sont remplies : entrée possible."
                            : `En attente — ${motifC(chart?.sweep_c?.bloque_a || (mkt.loop_gate || "").replace(/^evaluate_sweep: /, "")) || "calcul en cours…"}`}
                      </div>
                      {!mkt.position && mkt.loop_gate && !mkt.loop_gate.startsWith("evaluate_sweep") && (
                        <div style={{ fontSize: 11, color: COLORS.amber, marginTop: 4 }}>
                          Entrée suspendue par le bot : {mkt.loop_gate.replace(/_/g, " ")}
                        </div>
                      )}
                      <div style={{ fontSize: 10, color: COLORS.sub, marginTop: 4 }}>
                        Ce n'est pas un blocage du bot : la stratégie attend simplement que ses conditions soient réunies. Détail des étapes sous le graphique.
                      </div>
                    </>
                  )}
                </div>
              )}

              {/* news */}
              <div style={{ borderTop: `1px solid ${COLORS.border}`, paddingTop: 10, marginTop: 6 }}>
                <div style={{ fontSize: 12, color: COLORS.sub, marginBottom: 4 }}>Prochaine news majeure</div>
                {state?.news?.next_event ? (
                  <div>
                    <div style={{ fontSize: 13 }}>{state.news.next_event.title}</div>
                    <div style={{ fontSize: 12, color: COLORS.amber }}>
                      ⏱ dans {hms(newsCountdown)} {state.news.blocked ? "· 🛑 BLOQUÉ" : ""}
                    </div>
                  </div>
                ) : newsFeed?.upcoming_events?.length > 0 ? (
                  <div>
                    <div style={{ fontSize: 13 }}>{newsFeed.upcoming_events[0].event}</div>
                    <div style={{ fontSize: 11, color: COLORS.sub }}>
                      {newsFeed.upcoming_events[0].time} UTC · {newsFeed.upcoming_events[0].currency}
                      {newsFeed.upcoming_events[0].impact === "high" && (
                        <span style={{ color: COLORS.red, marginLeft: 4 }}>● fort impact</span>
                      )}
                    </div>
                  </div>
                ) : (
                  <div style={{ fontSize: 13, color: COLORS.sub }}>Aucune news imminente</div>
                )}
                {state?.news?.time_blocked && (
                  <div style={{ fontSize: 11, color: COLORS.sub, marginTop: 6 }}>
                    Bloqué par l'actu — aujourd'hui : {fmt(state.news.time_blocked.today?.blocked_minutes, 0)} min
                    {state.news.time_blocked.today?.n_events > 0 && ` (${state.news.time_blocked.today.n_events} event${state.news.time_blocked.today.n_events > 1 ? "s" : ""})`}
                    {" · "}7 prochains jours : {fmt(state.news.time_blocked.next_7d?.blocked_minutes, 0)} min
                    {state.news.time_blocked.next_7d?.n_events > 0 && ` (${state.news.time_blocked.next_7d.n_events} event${state.news.time_blocked.next_7d.n_events > 1 ? "s" : ""})`}
                  </div>
                )}
              </div>



              <div style={{ display: "flex", gap: 8, marginTop: 12 }}>
                <button onClick={toggleBot} className="btn-action" style={{ ...tabBtn(false), flex: 1 }}>
                  Pause / Reprise
                </button>
                <button onClick={switchLive}
                  style={{ ...tabBtn(false), flex: 1,
                    borderColor: state?.mode === "live" ? COLORS.red : COLORS.border,
                    color: state?.mode === "live" ? COLORS.red : COLORS.text }}>
                  {state?.mode === "live" ? "→ Paper" : "→ Live"}
                </button>
                {/* Le filtre de session ne s'applique pas à la C (main.py, can_enter_session). */}
                {!isC && (
                <button onClick={toggle247}
                  style={{ ...tabBtn(false), flex: 1,
                    background: !sessionFilterOn ? COLORS.green : "transparent",
                    borderColor: !sessionFilterOn ? COLORS.green : COLORS.border,
                    color: !sessionFilterOn ? "#fff" : COLORS.text }}>
                  {!sessionFilterOn ? "24/7 ON" : "Sessions"}
                </button>
                )}
              </div>
              <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
                <div style={{ flex: 1, padding: "5px 10px", borderRadius: 4, fontSize: 12,
                  background: strategyMode === "B" ? COLORS.blue + "22" : COLORS.amber + "22",
                  border: `1px solid ${strategyMode === "B" ? COLORS.blue : COLORS.amber}55`,
                  color: strategyMode === "B" ? COLORS.blue : COLORS.amber, textAlign: "center" }}>
                  {activeMarket === "EURUSD" ? "EUR/USD → ICT / Order Blocks (B)" : "XAU/USD → Balayage D1→H1→M15 (C, non validée)"}
                </div>
              </div>

            </div>
          </div>

          {isC && <WalkForwardC onLogout={onLogout} />}

          {/* ===== history + equity ===== */}
          <div className="history-layout section-gap" style={{ display: "grid", gridTemplateColumns: "1.4fr 1fr", gap: 14, marginTop: 14 }}>
            <div className="dashboard-panel" style={panel()}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 6 }}>
                <h3 style={{ margin: 0, fontSize: 14 }}>
                  {tradesScope === "today" ? "Historique du jour" : "Tout l'historique"}
                </h3>
                <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                  <button onClick={() => setTradesScope("today")} style={{ ...tabBtn(tradesScope === "today"), fontSize: 11, padding: "3px 8px" }}>Aujourd'hui</button>
                  <button onClick={() => setTradesScope("all")} style={{ ...tabBtn(tradesScope === "all"), fontSize: 11, padding: "3px 8px" }}>Tout</button>
                  {!lockMarket && (<>
                  <span style={{ color: COLORS.border, margin: "0 2px" }}>|</span>
                  <button onClick={() => setTradesSymbol("ALL")} style={{ ...tabBtn(tradesSymbol === "ALL"), fontSize: 11, padding: "3px 8px" }}>Tous</button>
                  <button onClick={() => setTradesSymbol("XAUUSD")} style={{ ...tabBtn(tradesSymbol === "XAUUSD"), fontSize: 11, padding: "3px 8px", color: tradesSymbol === "XAUUSD" ? undefined : COLORS.amber }}>XAU</button>
                  <button onClick={() => setTradesSymbol("EURUSD")} style={{ ...tabBtn(tradesSymbol === "EURUSD"), fontSize: 11, padding: "3px 8px", color: tradesSymbol === "EURUSD" ? undefined : "#6ab0f5" }}>EUR</button>
                  </>)}
                  <button onClick={handleCleanupDuplicates} disabled={cleanupLoading}
                    title="Supprimer les trades en double (même entrée, même minute)"
                    style={{ fontSize: 10, padding: "3px 7px", background: "transparent", border: `1px solid ${COLORS.red}`, color: COLORS.red, borderRadius: 4, cursor: "pointer", opacity: cleanupLoading ? 0.5 : 1 }}>
                    {cleanupLoading ? "…" : "🗑 Doublons"}
                  </button>
                  <button onClick={handleResetHistory}
                    title="Supprimer TOUT l'historique et remettre les stats à zéro"
                    style={{ fontSize: 10, padding: "3px 7px", background: "transparent", border: `1px solid #ff4444`, color: "#ff4444", borderRadius: 4, cursor: "pointer", fontWeight: 700 }}>
                    ⚠ Reset
                  </button>
                  {cleanupResult && (
                    <span style={{ fontSize: 10, color: cleanupResult.deleted > 0 ? COLORS.green : COLORS.sub }}>
                      {cleanupResult.deleted > 0 ? `${cleanupResult.deleted} supprimé(s)` : "Aucun doublon"}
                    </span>
                  )}
                </div>
              </div>
              {(() => {
                const filteredTrades = (trades.trades || [])
                  .filter((t) => t.status === "closed" && (tradesSymbol === "ALL" || (t.symbol || "XAUUSD") === tradesSymbol));
                const wins = filteredTrades.filter((t) => (t.pnl || 0) > 0).length;
                const totalPnl = filteredTrades.reduce((s, t) => s + (t.pnl || 0), 0);
                const wr = filteredTrades.length > 0 ? Math.round(wins / filteredTrades.length * 100) : null;
                const xauCount = (trades.trades || []).filter((t) => t.status === "closed" && (t.symbol || "XAUUSD") === "XAUUSD").length;
                const eurCount = (trades.trades || []).filter((t) => t.status === "closed" && (t.symbol || "XAUUSD") === "EURUSD").length;
                return (
                  <>
                    <div style={{ display: "flex", gap: 12, marginBottom: 8, fontSize: 11 }}>
                      {tradesSymbol !== "ALL" && filteredTrades.length > 0 && (
                        <>
                          <span style={{ color: COLORS.sub }}>{filteredTrades.length} trades</span>
                          <span style={{ color: wr >= 50 ? COLORS.green : COLORS.red }}>WR {wr}%</span>
                          <span style={{ color: totalPnl >= 0 ? COLORS.green : COLORS.red, fontWeight: 600 }}>P&L {totalPnl >= 0 ? "+" : ""}{totalPnl.toFixed(2)}$</span>
                        </>
                      )}
                      {tradesSymbol === "ALL" && (xauCount > 0 || eurCount > 0) && (
                        <>
                          <span style={{ color: COLORS.amber }}>XAU: {xauCount}</span>
                          <span style={{ color: "#6ab0f5" }}>EUR: {eurCount}</span>
                        </>
                      )}
                    </div>
                    <div className="table-scroll" style={{ maxHeight: 230, overflowY: "auto" }}>
                      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, minWidth: 520 }}>
                        <thead>
                          <tr style={{ color: COLORS.sub, textAlign: "left" }}>
                            <th style={th}>{tradesScope === "all" ? "Date / Heure" : "Heure"}</th>
                            <th style={th}>Actif</th>
                            <th style={th}>Dir</th>
                            <th style={th}>Entrée</th>
                            <th style={th}>Sortie</th>
                            <th style={th}>Risque max</th>
                            <th style={th}>Gain pot.</th>
                            <th style={th}>Résultat</th>
                            <th style={th}>Raison</th>
                            <th style={{ ...th, width: 20 }}></th>
                          </tr>
                        </thead>
                        <tbody>
                    {filteredTrades.slice().reverse().map((t) => {
                      const cs = t.symbol === "EURUSD" ? 100000 : 100;
                      const sign = t.direction === "long" ? 1 : -1;
                      // Split réel 50%/50% (TP1 puis TP2 sur le reste), comme le panel du
                      // trade actif ci-dessus (gainTp1/gainTp2) — pas "100% de la mise à
                      // chaque niveau", qui ne correspond à aucun scénario réel de la stratégie.
                      const gTp1 = t.take_profit1 && t.entry_price && t.volume
                        ? sign * (t.take_profit1 - t.entry_price) * (t.volume * 0.5) * cs : null;
                      const gTp2 = (t.take_profit2 && t.entry_price && t.volume && gTp1 != null)
                        ? gTp1 + sign * (t.take_profit2 - t.entry_price) * (t.volume * 0.5) * cs : null;
                      const dp = t.symbol === "EURUSD" ? 5 : 2;
                      return (
                        <tr key={t.id} style={{ borderTop: `1px solid ${COLORS.border}` }}>
                          <td style={td}>
                            {tradesScope === "all" ? (
                              <span>
                                <span style={{ color: COLORS.sub, fontSize: 10 }}>{t.date_cet || new Date(t.entry_time).toLocaleDateString("fr-FR")} </span>
                                {fmtLocalTime(t.entry_time)}
                              </span>
                            ) : fmtLocalTime(t.entry_time)}
                            {t.duration_min != null && (
                              <div style={{ fontSize: 9, color: COLORS.sub }}>
                                {t.duration_min < 1 ? "<1 min" : `${fmt(t.duration_min, 1)} min`}
                              </div>
                            )}
                          </td>
                          <td style={{ ...td, color: COLORS.sub, fontSize: 11 }}>
                            {t.symbol || "XAUUSD"}
                          </td>
                          <td style={{ ...td, color: t.direction === "long" ? COLORS.green : COLORS.red }}>
                            {t.direction === "long" ? "LONG" : "SHORT"}
                          </td>
                          <td style={td}>{fmt(t.entry_price, dp)}</td>
                          <td style={td}>
                            {fmt(t.exit_price, dp)}
                            <div style={{ fontSize: 9, color: COLORS.sub }}>
                              SL: {fmt(t.stop_loss, dp + 1)}
                            </div>
                          </td>
                          <td style={{ ...td, color: COLORS.red }} title="Perte si le SL est touché avant TP1 (position complète)">
                            {t.risk_amount ? money(-t.risk_amount) : "—"}
                            <div style={{ fontSize: 9, color: COLORS.sub }}>
                              {t.volume != null ? `${fmt(t.volume, 3)} lots` : "—"}
                            </div>
                          </td>
                          <td style={{ ...td, fontSize: 11 }}>
                            {gTp1 != null ? (
                              <span title={`Si TP1 puis BE (reste à 0) : ${money(gTp1)} · Si TP1+TP2 atteints : ${money(gTp2)}`}>
                                <span style={{ color: COLORS.green }}>{money(gTp1)}</span>
                                {gTp2 != null && (
                                  <span style={{ color: COLORS.sub }}> / {money(gTp2)}</span>
                                )}
                              </span>
                            ) : "—"}
                          </td>
                          <td style={{ ...td, fontWeight: 600, color: (t.pnl || 0) >= 0 ? COLORS.green : COLORS.red }}>
                            {money(t.pnl)}
                          </td>
                          <td style={{ ...td, fontSize: 10, color: COLORS.sub }}>
                            {EXIT_REASON_LABELS[t.exit_reason] || t.exit_reason || "—"}
                          </td>
                          <td style={td}>
                            <button onClick={() => handleDeleteTrade(t.id)}
                              disabled={deletingTrade === t.id}
                              title="Supprimer ce trade"
                              style={{ background: "transparent", border: "none", color: COLORS.red, cursor: "pointer", fontSize: 13, padding: "0 2px", opacity: deletingTrade === t.id ? 0.4 : 0.6, lineHeight: 1 }}>
                              ✕
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                    {filteredTrades.length === 0 && (
                      <tr><td style={{ ...td, color: COLORS.sub }} colSpan={8}>Aucun trade{tradesSymbol !== "ALL" ? ` ${tradesSymbol}` : ""} clôturé</td></tr>
                    )}
                        </tbody>
                      </table>
                    </div>
                  </>
                );
              })()}
            </div>

            <div className="dashboard-panel" style={panel()}>
              <h3 style={{ margin: "0 0 10px", fontSize: 14 }}>Équité intraday</h3>
              <div className="chart-container" style={{ height: 210 }}>
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={(trades.equity_curve || []).map((p, i) => ({
                  i, equity: p.equity, t: fmtLocalTime(p.ts),
                }))}>
                  <defs>
                    <linearGradient id="eq" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={COLORS.green} stopOpacity={0.5} />
                      <stop offset="100%" stopColor={COLORS.green} stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke={COLORS.border} strokeDasharray="3 3" />
                  <XAxis dataKey="t" stroke={COLORS.sub} fontSize={11} />
                  <YAxis stroke={COLORS.sub} fontSize={11} domain={["auto", "auto"]} />
                  <Tooltip contentStyle={{ background: COLORS.panel, border: `1px solid ${COLORS.border}` }} />
                  <Area type="monotone" dataKey="equity" stroke={COLORS.green} fill="url(#eq)" strokeWidth={2} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>
          </div>

          {/* ===== alerts feed ===== */}
          <div className="dashboard-panel alerts-panel" style={{ ...panel(), marginTop: 14 }}>
            <h3 style={{ margin: "0 0 8px", fontSize: 14 }}>Alertes</h3>
            <div style={{ display: "flex", flexDirection: "column", gap: 4, maxHeight: 130, overflowY: "auto" }}>
              {(state?.alerts || []).slice().reverse().map((a, i) => (
                <div key={i} style={{ fontSize: 12, color: alertColor(a.kind) }}>
                  <span style={{ color: COLORS.sub }}>{fmtLocalTime(a.ts, true)} </span>
                  {a.message}
                </div>
              ))}
              {(state?.alerts || []).length === 0 && (
                <span style={{ fontSize: 12, color: COLORS.sub }}>Aucune alerte</span>
              )}
            </div>
          </div>

          {/* ===== actualités forex (Finnhub) ===== */}
          {newsFeed?.latest_news?.length > 0 && (
            <div className="dashboard-panel section-gap" style={{ ...panel(), marginTop: 14 }}>
              <h3 style={{ margin: "0 0 8px", fontSize: 14 }}>Actualités</h3>
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {newsFeed.latest_news.slice(0, 5).map((item, i) => {
                  const ts = item.datetime
                    ? new Date(item.datetime * 1000).toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit" })
                    : "";
                  const headline = item.headline.length > 80
                    ? item.headline.slice(0, 79) + "…"
                    : item.headline;
                  return (
                    <div key={i} style={{ fontSize: 11, lineHeight: 1.4 }}>
                      <span style={{ color: COLORS.sub, marginRight: 6 }}>{ts}</span>
                      {item.url ? (
                        <a href={item.url} target="_blank" rel="noopener noreferrer"
                          style={{ color: COLORS.text, textDecoration: "none" }}
                          onMouseEnter={(e) => e.target.style.color = COLORS.blue}
                          onMouseLeave={(e) => e.target.style.color = COLORS.text}>
                          {headline}
                        </a>
                      ) : (
                        <span style={{ color: COLORS.text }}>{headline}</span>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
      </>
    </div>
  );
}

/* ---------------------------- small UI bits ----------------------------- */
const alertColor = (k) =>
  k === "entry" ? COLORS.green : k === "exit" ? COLORS.blue
    : k === "danger" ? COLORS.red : k === "warn" ? COLORS.amber : COLORS.text;

const panel = () => ({
  background: COLORS.panel, border: `1px solid ${COLORS.border}`,
  borderRadius: 10, padding: 14,
});
const tabBtn = (active, small) => ({
  background: active ? COLORS.blue : "transparent",
  color: active ? "#fff" : COLORS.text,
  border: `1px solid ${active ? COLORS.blue : COLORS.border}`,
  borderRadius: 6, padding: small ? "3px 10px" : "6px 14px",
  fontSize: small ? 12 : 13, cursor: "pointer", fontWeight: 500,
});
const th = { padding: "6px 8px", fontWeight: 500 };
const td = { padding: "6px 8px" };


function Stat({ label, value, color, big }) {
  return (
    <div style={panel()}>
      <div style={{ fontSize: 11, color: COLORS.sub, textTransform: "uppercase", letterSpacing: 0.5 }}>{label}</div>
      <div style={{ fontSize: big ? 24 : 18, fontWeight: 700, color, marginTop: 4 }}>{value}</div>
    </div>
  );
}
function Row({ k, v, inline, color }) {
  if (inline)
    return (
      <span style={{ fontSize: 12, color: COLORS.sub }}>
        {k}: <span style={{ color: color || COLORS.text }}>{v}</span>
      </span>
    );
  return (
    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
      <span style={{ color: COLORS.sub }}>{k}</span>
      <span style={{ color: color || COLORS.text }}>{v}</span>
    </div>
  );
}
function Legend({ c, t }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
      <span style={{ width: 10, height: 2, background: c, display: "inline-block" }} /> {t}
    </span>
  );
}
function ProgressBar({ label, value, done }) {
  const v = done ? 1 : Math.max(0, Math.min(value ?? 0, 1));
  return (
    <div style={{ marginBottom: 6 }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: COLORS.sub }}>
        <span>{label} {done ? "✓" : ""}</span>
        <span>{(v * 100).toFixed(0)}%</span>
      </div>
      <div style={{ height: 6, background: "#1a2233", borderRadius: 3, marginTop: 2 }}>
        <div style={{ width: `${v * 100}%`, height: "100%", borderRadius: 3,
          background: done ? COLORS.green : COLORS.blue, transition: "width .5s" }} />
      </div>
    </div>
  );
}
