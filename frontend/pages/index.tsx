import React, { useEffect, useMemo, useState } from "react";
import Head from "next/head";
import { Activity, AlertTriangle, Layers, RefreshCw, ShieldAlert, TrendingUp } from "lucide-react";

interface Latest {
  as_of: string;
  horizon_sessions: number;
  har_vol_ann: number;
  garch_vol_ann: number;
  realized_5d_vol_ann: number;
  realized_22d_vol_ann: number;
  p_high_regime: number;
  regime: string;
  regime_state_median_vol_ann: number[];
  regime_stay_prob: number[];
  run_utc: string;
  note: string;
}

interface ModelRow {
  qlike: number;
  rmse_log: number;
  dm_t_vs_har: number | null;
}

interface Evaluation {
  task: string;
  config: { refit_har?: number; refit_garch?: number; refit_hmm: number };
  n_origins: number;
  oos_range: string[];
  models: Record<string, ModelRow>;
  qlike_by_year: Record<string, Record<string, number>>;
}

interface Strategy {
  sharpe: number;
  ann_return: number;
  ann_vol: number;
  max_drawdown: number;
  avg_weight: number;
  annual_turnover: number;
  sharpe_diff_vs_bh_ci95: number[];
}

interface Backtest {
  period: string[];
  n_days: number;
  config: { cost_per_turnover: number; rf_annual_assumption: number };
  buy_and_hold: { sharpe: number; ann_return: number; ann_vol: number; max_drawdown: number };
  strategies: Record<string, Strategy>;
}

interface Root {
  run_utc: string;
  data_range: string[];
  version: string;
}

interface HistRow {
  date: string;
  realized_next5_vol_ann: number;
  har_vol_ann: number;
  garch_vol_ann: number;
  p_high?: number;
}

const MODEL_NAMES: Record<string, string> = {
  rw: "Last 5-day mean",
  ewma: "EWMA (0.94)",
  garch: "GARCH(1,1)-t",
  har: "HAR-RV",
  har_regime: "HAR + regime prob.",
};

const API_FALLBACK = "https://volatility-intelligence-platform.onrender.com";

const pct = (v: number | null | undefined, d = 1) =>
  v == null || Number.isNaN(v) ? "n/a" : (v * 100).toFixed(d) + "%";

const resolveApiUrl = () => {
  if (process.env.NEXT_PUBLIC_API_URL) return process.env.NEXT_PUBLIC_API_URL;
  if (typeof window !== "undefined") {
    const h = window.location.hostname;
    if (h === "localhost" || h === "127.0.0.1") return "http://localhost:8000";
  }
  return API_FALLBACK;
};

const getJson = async <T,>(url: string): Promise<T> => {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Status ${r.status} for ${url}`);
  return r.json();
};

/* Small dependency-free line chart: realised vs forecast volatility. */
function VolChart({ rows }: { rows: HistRow[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const W = 800;
  const H = 280;
  const pad = { l: 44, r: 12, t: 12, b: 26 };
  const series = [
    { key: "realized_next5_vol_ann" as const, label: "Realised, next 5 sessions", color: "#e2e8f0", width: 1.6 },
    { key: "har_vol_ann" as const, label: "HAR-RV forecast", color: "#60a5fa", width: 1.4 },
    { key: "garch_vol_ann" as const, label: "GARCH forecast", color: "#34d399", width: 1.4 },
  ];
  if (rows.length < 2) return <div className="text-xs text-slate-500 py-8 text-center">No history available.</div>;

  const all = rows.flatMap((r) => series.map((s) => r[s.key] * 100));
  const yMax = Math.ceil(Math.max(...all) / 5) * 5;
  const x = (i: number) => pad.l + (i / (rows.length - 1)) * (W - pad.l - pad.r);
  const y = (v: number) => pad.t + (1 - (v * 100) / yMax) * (H - pad.t - pad.b);
  const path = (key: (typeof series)[number]["key"]) =>
    rows.map((r, i) => `${i === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(r[key]).toFixed(1)}`).join(" ");
  const ticks = [0, 1, 2, 3, 4, 5].map((k) => (yMax * k) / 5);
  const labelIdx = [0, Math.floor(rows.length / 2), rows.length - 1];
  const h = hover != null ? rows[hover] : null;

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    const i = Math.round(((px - pad.l) / (W - pad.l - pad.r)) * (rows.length - 1));
    setHover(Math.max(0, Math.min(rows.length - 1, i)));
  };

  return (
    <div>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-400 mb-2">
        {series.map((s) => (
          <span key={s.key} className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 inline-block" style={{ background: s.color }} />
            {s.label}
          </span>
        ))}
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-2 inline-block rounded-sm bg-rose-500/20 border border-rose-500/40" />
          High-vol regime (P &ge; 0.5)
        </span>
      </div>
      <div className="h-5 text-xs font-mono text-slate-300 mb-1">
        {h
          ? `${h.date}  realised ${pct(h.realized_next5_vol_ann)}  HAR ${pct(h.har_vol_ann)}  GARCH ${pct(h.garch_vol_ann)}${h.p_high != null ? `  P(high) ${h.p_high.toFixed(2)}` : ""}`
          : "Hover the chart for values"}
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto"
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
        role="img"
        aria-label="Realised and forecast volatility"
      >
        {rows.map((r, i) =>
          (r.p_high ?? 0) >= 0.5 ? (
            <rect
              key={`reg-${i}`}
              x={x(Math.max(0, i - 0.5))}
              y={pad.t}
              width={Math.max(1.5, (W - pad.l - pad.r) / Math.max(1, rows.length - 1))}
              height={H - pad.t - pad.b}
              fill="rgba(244, 63, 94, 0.14)"
            />
          ) : null
        )}
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={y(t / 100)} y2={y(t / 100)} stroke="#1e293b" strokeWidth="1" />
            <text x={pad.l - 6} y={y(t / 100) + 3} textAnchor="end" fontSize="10" fill="#64748b">
              {t.toFixed(0)}%
            </text>
          </g>
        ))}
        {labelIdx.map((i) => (
          <text key={i} x={x(i)} y={H - 8} textAnchor={i === 0 ? "start" : i === rows.length - 1 ? "end" : "middle"} fontSize="10" fill="#64748b">
            {rows[i].date}
          </text>
        ))}
        {series.map((s) => (
          <path key={s.key} d={path(s.key)} fill="none" stroke={s.color} strokeWidth={s.width} strokeLinejoin="round" />
        ))}
        {hover != null && (
          <line x1={x(hover)} x2={x(hover)} y1={pad.t} y2={H - pad.b} stroke="#475569" strokeWidth="1" strokeDasharray="3 3" />
        )}
      </svg>
    </div>
  );
}

export default function Home() {
  const [root, setRoot] = useState<Root | null>(null);
  const [latest, setLatest] = useState<Latest | null>(null);
  const [evaln, setEvaln] = useState<Evaluation | null>(null);
  const [bt, setBt] = useState<Backtest | null>(null);
  const [hist, setHist] = useState<HistRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [apiUrl, setApiUrl] = useState<string>(process.env.NEXT_PUBLIC_API_URL || API_FALLBACK);

  const fetchData = async (attempt = 1, maxAttempts = 4) => {
    setLoading(true);
    const api = resolveApiUrl();
    setApiUrl(api);
    try {
      const [r, l, e, b, h] = await Promise.all([
        getJson<Root>(`${api}/`),
        getJson<Latest>(`${api}/forecast/latest`),
        getJson<Evaluation>(`${api}/evaluation`),
        getJson<Backtest>(`${api}/backtest`),
        getJson<HistRow[]>(`${api}/history?last_n=250`),
      ]);
      setRoot(r);
      setLatest(l);
      setEvaln(e);
      setBt(b);
      setHist(h);
      setError(null);
      setLoading(false);
    } catch (err) {
      console.warn(`API attempt ${attempt}/${maxAttempts} failed:`, err);
      if (attempt < maxAttempts) {
        setError(`Render free tier is spinning up (cold start). Retrying (attempt ${attempt + 1}/${maxAttempts} in 4s)...`);
        setTimeout(() => fetchData(attempt + 1, maxAttempts), 4000);
      } else {
        setError("Backend API is offline. No data to show.");
        setLoading(false);
      }
    }
  };

  useEffect(() => {
    fetchData();
  }, []);

  const staleDays = useMemo(() => {
    if (!latest) return 0;
    return Math.floor((Date.now() - Date.parse(latest.as_of)) / 86400000);
  }, [latest]);

  const modelOrder = ["rw", "ewma", "garch", "har", "har_regime"];
  const bestModel = evaln ? modelOrder.reduce((a, b) => (evaln.models[a].qlike <= evaln.models[b].qlike ? a : b)) : "";

  const sigText = (t: number | null) => {
    if (t == null) return "-";
    if (t < -1.96) return "HAR better";
    if (t > 1.96) return "Model better";
    return "No";
  };

  const btSummary = useMemo(() => {
    if (!bt) return "";
    const rows = Object.values(bt.strategies);
    const dd = rows.filter((s) => s.max_drawdown > bt.buy_and_hold.max_drawdown).length;
    const sh = rows.filter((s) => s.sharpe > bt.buy_and_hold.sharpe).length;
    const neg = rows.filter((s) => s.sharpe_diff_vs_bh_ci95[1] < 0).length;
    const pos = rows.filter((s) => s.sharpe_diff_vs_bh_ci95[0] > 0).length;
    return `Max drawdown was smaller than buy-and-hold in ${dd} of ${rows.length} variants. Sharpe was above buy-and-hold in ${sh} of ${rows.length}; the Sharpe difference was significantly positive in ${pos} and significantly negative in ${neg}.`;
  }, [bt]);

  const yearsText = useMemo(() => {
    if (!evaln) return "";
    const cols = ["rw", "ewma", "garch", "har"];
    const years = Object.values(evaln.qlike_by_year);
    const wins: Record<string, number> = { rw: 0, ewma: 0, garch: 0, har: 0 };
    years.forEach((row) => {
      const best = cols.reduce((a, b) => (row[a] <= row[b] ? a : b));
      wins[best] += 1;
    });
    return `By calendar year (${years.length} years), the lowest QLIKE went to ` + cols.map((c) => `${MODEL_NAMES[c]} ${wins[c]}`).join(", ") + ".";
  }, [evaln]);

  const regimeLabel = latest ? (latest.regime === "high-vol" ? "Stormier state" : "Calmer state") : "n/a";
  const regimeStyle =
    latest?.regime === "high-vol"
      ? "text-rose-400 border-rose-500/30 bg-rose-500/10"
      : "text-emerald-400 border-emerald-500/30 bg-emerald-500/10";

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 selection:bg-blue-600 selection:text-white pb-16">
      <Head>
        <title>Volatility Intelligence Platform | Nifty 50</title>
        <meta
          name="description"
          content="Walk-forward volatility forecasts for the Nifty 50: HAR-RV vs GARCH vs naive baselines, causal HMM regimes, and a volatility-targeting overlay backtest."
        />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
      </Head>

      <header className="sticky top-0 z-50 border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-blue-600 to-indigo-500 flex items-center justify-center shadow-lg shadow-blue-500/20">
              <Activity className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="font-bold text-base sm:text-lg tracking-tight">Volatility Intelligence Platform</div>
              <p className="text-xs text-slate-400">Nifty 50 · HAR-RV · GARCH · causal HMM</p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <div className="hidden md:flex items-center gap-2 px-3 py-1 rounded-lg bg-slate-900 border border-slate-800 text-xs text-slate-400">
              API: <span className="text-slate-200 font-mono">{apiUrl}</span>
            </div>
            <button
              onClick={() => fetchData(1, 4)}
              disabled={loading}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 active:scale-95 border border-slate-700 text-xs font-medium text-slate-200 transition"
              title="Reload"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin text-blue-400" : ""}`} />
              <span>Reload</span>
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-8 space-y-8">
        {error && (
          <div className="p-4 rounded-xl border border-amber-500/30 bg-amber-500/10 text-amber-300 text-sm flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 flex-shrink-0" />
            <span>{error}</span>
          </div>
        )}
        {latest && staleDays > 7 && (
          <div className="p-4 rounded-xl border border-amber-500/30 bg-amber-500/10 text-amber-300 text-sm flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 flex-shrink-0" />
            <span>Data ends {latest.as_of}, {staleDays} days ago. The scheduled refresh may have failed.</span>
          </div>
        )}

        <section className="rounded-2xl border border-slate-800 bg-gradient-to-b from-slate-900/90 to-slate-950 p-6 sm:p-8 space-y-3">
          <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight">Next-week volatility forecast</h1>
          <p className="text-sm text-slate-400 max-w-3xl leading-relaxed">
            Walk-forward forecasts of the average daily volatility of the Nifty 50 over the next 5 sessions, compared
            against naive baselines. Regimes come from a causal two-state HMM that uses data up to each day only.
            Everything below is read from the last scheduled run; nothing is computed in the browser.
          </p>
          <div className="text-xs text-slate-500 font-mono">
            {root
              ? `Data ${root.data_range[0]} to ${root.data_range[1]} · run ${root.run_utc} · API v${root.version}`
              : "Loading run details..."}
          </div>
        </section>

        <section className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="rounded-2xl border border-blue-500/40 bg-gradient-to-b from-blue-950/20 to-slate-900/60 p-6 space-y-3">
            <div className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-blue-400">
              <TrendingUp className="w-3.5 h-3.5" />
              Forecast, next {latest?.horizon_sessions ?? 5} sessions
            </div>
            <div className="text-xs text-slate-400">As of close {latest?.as_of ?? "n/a"}</div>
            <div className="text-3xl font-black tracking-tight text-white">{pct(latest?.har_vol_ann)}</div>
            <div className="text-xs text-slate-400">HAR-RV, annualised volatility</div>
            <div className="pt-2 border-t border-slate-800/60 text-xs flex justify-between">
              <span className="text-slate-400">GARCH(1,1)-t</span>
              <span className="font-mono text-emerald-400 font-bold">{pct(latest?.garch_vol_ann)}</span>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-3">
            <div className="text-xs font-bold uppercase tracking-wider text-slate-400">Realised volatility (range-based)</div>
            <div className="flex justify-between items-end">
              <div>
                <div className="text-2xl font-black text-white">{pct(latest?.realized_5d_vol_ann)}</div>
                <div className="text-xs text-slate-400">last 5 sessions</div>
              </div>
              <div className="text-right">
                <div className="text-2xl font-black text-white">{pct(latest?.realized_22d_vol_ann)}</div>
                <div className="text-xs text-slate-400">last 22 sessions</div>
              </div>
            </div>
            <p className="text-xs text-slate-500 leading-relaxed">
              Built from daily open, high, low and close: overnight gap squared plus Parkinson range variance.
            </p>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-3">
            <div className="text-xs font-bold uppercase tracking-wider text-slate-400">Regime (causal HMM)</div>
            <span className={`inline-flex px-3 py-1 rounded-full text-xs font-semibold border ${regimeStyle}`}>{regimeLabel}</span>
            <div className="text-xs text-slate-400">
              P(stormier state) = <span className="font-mono text-white">{latest ? latest.p_high_regime.toFixed(3) : "n/a"}</span>
            </div>
            <p className="text-xs text-slate-500 leading-relaxed">
              The two states are fitted, not fixed bands. Median volatility: calmer {pct(latest?.regime_state_median_vol_ann?.[0])},
              stormier {pct(latest?.regime_state_median_vol_ann?.[1])}.
            </p>
          </div>
        </section>

        <section className="rounded-2xl border border-slate-800 bg-slate-900/50 p-6 space-y-3">
          <h2 className="text-base font-bold flex items-center gap-2">
            <Activity className="w-4 h-4 text-blue-400" />
            Forecast vs realised volatility, last {hist.length} sessions
          </h2>
          <p className="text-xs text-slate-400">
            Each point is a forecast made at that day&apos;s close. The white line is the volatility that actually followed over the next 5 sessions.
          </p>
          <VolChart rows={hist} />
        </section>

        <section className="rounded-2xl border border-slate-800 bg-slate-900/50 p-6 space-y-4">
          <h2 className="text-base font-bold flex items-center gap-2">
            <Layers className="w-4 h-4 text-blue-400" />
            Which model forecasts best?
          </h2>
          {evaln && (
            <>
              <p className="text-xs text-slate-400">
                {evaln.n_origins} walk-forward forecasts, {evaln.oos_range[0]} to {evaln.oos_range[1]}, refit on past data only. QLIKE: lower is
                better. DM t &lt; 0 means HAR has the lower loss; |t| &gt; 1.96 is significant at 5%.
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2 px-2">Model</th>
                      <th className="py-2 px-2 text-right">QLIKE</th>
                      <th className="py-2 px-2 text-right">RMSE (log var)</th>
                      <th className="py-2 px-2 text-right">DM t vs HAR</th>
                      <th className="py-2 px-2">Significant at 5%</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono">
                    {modelOrder.map((m) => {
                      const row = evaln.models[m];
                      return (
                        <tr key={m} className={m === bestModel ? "bg-blue-500/10" : ""}>
                          <td className="py-2 px-2 font-sans text-slate-200">{MODEL_NAMES[m]}</td>
                          <td className="py-2 px-2 text-right">{row.qlike.toFixed(4)}</td>
                          <td className="py-2 px-2 text-right">{row.rmse_log.toFixed(4)}</td>
                          <td className="py-2 px-2 text-right">{row.dm_t_vs_har == null ? "-" : row.dm_t_vs_har.toFixed(2)}</td>
                          <td className="py-2 px-2 font-sans text-slate-300">{sigText(row.dm_t_vs_har)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <p className="text-xs text-slate-300">
                Lowest average QLIKE: <span className="font-bold">{MODEL_NAMES[bestModel]}</span>. Adding the regime probability to HAR{" "}
                {(evaln.models.har_regime.dm_t_vs_har ?? 0) > 1.96 && evaln.models.har_regime.qlike < evaln.models.har.qlike
                  ? "gives a significant gain."
                  : "does not give a significant gain."}
              </p>
              <div className="pt-2">
                <div className="text-xs font-semibold text-slate-300 mb-2">QLIKE by calendar year (lowest in bold)</div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        <th className="py-1.5 px-2">Year</th>
                        {["rw", "ewma", "garch", "har"].map((m) => (
                          <th key={m} className="py-1.5 px-2 text-right">{MODEL_NAMES[m]}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 font-mono">
                      {Object.entries(evaln.qlike_by_year).map(([yr, row]) => {
                        const cols = ["rw", "ewma", "garch", "har"];
                        const bestYr = cols.reduce((a, b) => (row[a] <= row[b] ? a : b));
                        return (
                          <tr key={yr}>
                            <td className="py-1.5 px-2 text-slate-300">{yr}</td>
                            {cols.map((m) => (
                              <td key={m} className={`py-1.5 px-2 text-right ${m === bestYr ? "font-bold text-blue-400" : "text-slate-400"}`}>
                                {row[m]?.toFixed(4)}
                              </td>
                            ))}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </section>

        <section className="rounded-2xl border border-slate-800 bg-slate-900/50 p-6 space-y-4">
          <h2 className="text-base font-bold flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-emerald-400" />
            Volatility-targeting overlay vs buy and hold
          </h2>
          {bt && (
            <>
              <p className="text-xs text-slate-400">
                Weight = min(1, target vol / forecast vol), earned the next day, rest in cash at a constant {pct(bt.config.rf_annual_assumption)} (assumption).
                Cost {pct(bt.config.cost_per_turnover)} per unit of turnover. Price returns, no dividends. {bt.period[0]} to {bt.period[1]}, {bt.n_days} days.
                Names read model_target_volatility, so har_target_10 means HAR forecasts with a 10% target.
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2 px-2">Strategy</th>
                      <th className="py-2 px-2 text-right">Sharpe</th>
                      <th className="py-2 px-2 text-right">Return</th>
                      <th className="py-2 px-2 text-right">Vol</th>
                      <th className="py-2 px-2 text-right">Max DD</th>
                      <th className="py-2 px-2 text-right">Avg weight</th>
                      <th className="py-2 px-2 text-right">Turnover/yr</th>
                      <th className="py-2 px-2 text-right">Sharpe diff 95% CI</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono">
                    <tr className="bg-slate-800/30">
                      <td className="py-2 px-2 font-sans text-slate-200">Buy and hold</td>
                      <td className="py-2 px-2 text-right">{bt.buy_and_hold.sharpe.toFixed(3)}</td>
                      <td className="py-2 px-2 text-right">{pct(bt.buy_and_hold.ann_return)}</td>
                      <td className="py-2 px-2 text-right">{pct(bt.buy_and_hold.ann_vol)}</td>
                      <td className="py-2 px-2 text-right">{pct(bt.buy_and_hold.max_drawdown)}</td>
                      <td className="py-2 px-2 text-right">1.00</td>
                      <td className="py-2 px-2 text-right">0</td>
                      <td className="py-2 px-2 text-right">-</td>
                    </tr>
                    {Object.entries(bt.strategies).map(([name, s]) => (
                      <tr key={name}>
                        <td className="py-2 px-2 font-sans text-slate-300">{name}</td>
                        <td className="py-2 px-2 text-right">{s.sharpe.toFixed(3)}</td>
                        <td className="py-2 px-2 text-right">{pct(s.ann_return)}</td>
                        <td className="py-2 px-2 text-right">{pct(s.ann_vol)}</td>
                        <td className="py-2 px-2 text-right">{pct(s.max_drawdown)}</td>
                        <td className="py-2 px-2 text-right">{s.avg_weight.toFixed(2)}</td>
                        <td className="py-2 px-2 text-right">{s.annual_turnover.toFixed(1)}</td>
                        <td className="py-2 px-2 text-right">
                          [{s.sharpe_diff_vs_bh_ci95[0].toFixed(2)}, {s.sharpe_diff_vs_bh_ci95[1].toFixed(2)}]
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="text-xs text-slate-300">{btSummary}</p>
            </>
          )}
        </section>

        <section className="rounded-xl border border-slate-800/60 bg-slate-900/30 p-5 text-xs text-slate-400 space-y-2">
          <div className="text-slate-300 font-semibold">Method and limits</div>
          <p className="leading-relaxed">
            The volatility proxy uses daily OHLC only (no intraday data). The HMM filter uses data up to each day; its parameters are refit every{" "}
            {evaln ? evaln.config.refit_hmm : "n/a"} sessions on past data. Forecasts for 5-session horizons overlap, so significance tests use
            Newey-West errors. {yearsText} Educational project, not investment advice. {latest?.note}
          </p>
        </section>
      </main>
    </div>
  );
}
