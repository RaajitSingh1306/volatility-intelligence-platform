import React, { useCallback, useEffect, useMemo, useState } from "react";
import Head from "next/head";

interface Latest {
  as_of: string;
  horizon_sessions: number;
  har_vol_ann: number;
  garch_vol_ann: number;
  realized_5d_vol_ann: number;
  realized_22d_vol_ann: number;
  p_high_regime: number;
  regime: string;
  regime_state_median_vol_ann?: number[];
  regime_stay_prob?: number[];
  run_utc?: string;
  note?: string;
}

interface ModelRow {
  qlike: number;
  rmse_log: number;
  dm_t_vs_har: number | null;
}

interface Evaluation {
  n_origins: number;
  oos_range: string[];
  config?: { refit_hmm?: number };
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
  config?: { cost_per_turnover?: number; rf_annual_assumption?: number };
  buy_and_hold: { sharpe: number; ann_return: number; ann_vol: number; max_drawdown: number };
  strategies: Record<string, Strategy>;
}

interface HistRow {
  date: string;
  realized_next5_vol_ann: number;
  har_vol_ann: number;
  garch_vol_ann: number;
}

const MODEL_NAMES: Record<string, string> = {
  rw: "Last 5-day mean",
  ewma: "EWMA (0.94)",
  garch: "GARCH(1,1)-t",
  har: "HAR-RV",
  har_regime: "HAR + regime prob.",
};
const YEAR_MODELS = ["rw", "ewma", "garch", "har"];
const API_FALLBACK = "https://volatility-intelligence-platform.onrender.com";

const pct = (v: number | null | undefined, d = 1) =>
  v == null || Number.isNaN(v) ? "n/a" : (v * 100).toFixed(d) + "%";
const num = (v: number | null | undefined, d = 3) =>
  v == null || Number.isNaN(v) ? "n/a" : v.toFixed(d);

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
  if (!r.ok) throw new Error("Status " + r.status + " for " + url);
  return r.json();
};

const toRows = (j: unknown): HistRow[] => {
  if (Array.isArray(j)) return j as HistRow[];
  const o = j as Record<string, unknown>;
  for (const k of ["rows", "data", "history"]) {
    if (Array.isArray(o?.[k])) return o[k] as HistRow[];
  }
  return [];
};

function VolChart({ rows }: { rows: HistRow[] }) {
  const W = 800;
  const H = 260;
  const p = { l: 44, r: 10, t: 10, b: 22 };
  const series = [
    { key: "realized_next5_vol_ann" as const, label: "Realised, next 5 sessions", color: "#e2e8f0" },
    { key: "har_vol_ann" as const, label: "HAR-RV forecast", color: "#60a5fa" },
    { key: "garch_vol_ann" as const, label: "GARCH forecast", color: "#34d399" },
  ];
  if (rows.length < 2) return <p className="text-sm text-gray-400">No history to chart.</p>;
  const vals: number[] = [];
  rows.forEach((r) => series.forEach((s) => Number.isFinite(r[s.key]) && vals.push(r[s.key])));
  const max = Math.max(...vals) * 1.05;
  const x = (i: number) => p.l + (i / (rows.length - 1)) * (W - p.l - p.r);
  const y = (v: number) => p.t + (1 - v / max) * (H - p.t - p.b);
  const path = (k: (typeof series)[number]["key"]) =>
    rows
      .map((r, i) => (Number.isFinite(r[k]) ? (i ? "L" : "M") + x(i).toFixed(1) + " " + y(r[k]).toFixed(1) : ""))
      .join(" ");
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * max);
  return (
    <div>
      <svg viewBox={"0 0 " + W + " " + H} className="w-full h-auto">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={p.l} x2={W - p.r} y1={y(t)} y2={y(t)} stroke="#1f2937" />
            <text x={p.l - 6} y={y(t) + 4} textAnchor="end" fontSize="11" fill="#9ca3af">
              {pct(t, 0)}
            </text>
          </g>
        ))}
        {series.map((s) => (
          <path key={s.key} d={path(s.key)} fill="none" stroke={s.color} strokeWidth={1.4} />
        ))}
        <text x={p.l} y={H - 6} fontSize="11" fill="#9ca3af">
          {rows[0].date}
        </text>
        <text x={W - p.r} y={H - 6} textAnchor="end" fontSize="11" fill="#9ca3af">
          {rows[rows.length - 1].date}
        </text>
      </svg>
      <div className="flex flex-wrap gap-4 text-xs text-gray-300 mt-2">
        {series.map((s) => (
          <span key={s.key}>
            <span style={{ color: s.color }}>{"\u25A0"}</span> {s.label}
          </span>
        ))}
      </div>
    </div>
  );
}

const Card = ({ title, children }: { title: string; children: React.ReactNode }) => (
  <section className="rounded-lg border border-gray-800 bg-gray-900/60 p-4">
    <h2 className="text-sm font-semibold text-gray-200 mb-3">{title}</h2>
    {children}
  </section>
);

const th = "text-left font-medium text-gray-400 py-1 pr-4 whitespace-nowrap";
const td = "py-1 pr-4 whitespace-nowrap tabular-nums";

export default function Home() {
  const [api] = useState(resolveApiUrl);
  const [latest, setLatest] = useState<Latest | null>(null);
  const [evaln, setEvaln] = useState<Evaluation | null>(null);
  const [bt, setBt] = useState<Backtest | null>(null);
  const [hist, setHist] = useState<HistRow[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const [stamp, setStamp] = useState("");

  const load = useCallback(async () => {
    setErr(null);
    try {
      const [l, e, b] = await Promise.all([
        getJson<Latest>(api + "/forecast/latest"),
        getJson<Evaluation>(api + "/evaluation"),
        getJson<Backtest>(api + "/backtest"),
      ]);
      setLatest(l);
      setEvaln(e);
      setBt(b);
      setStamp(new Date().toLocaleTimeString());
    } catch (x) {
      setErr(x instanceof Error ? x.message : String(x));
      return;
    }
    try {
      setHist(toRows(await getJson<unknown>(api + "/history?last_n=500")));
    } catch {
      setHist([]);
    }
  }, [api]);

  useEffect(() => {
    load();
  }, [load]);

  const bestModel = useMemo(() => {
    if (!evaln) return "";
    return Object.entries(evaln.models).reduce((a, b) => (b[1].qlike < a[1].qlike ? b : a))[0];
  }, [evaln]);

  const yearsText = useMemo(() => {
    if (!evaln) return "";
    const years = Object.values(evaln.qlike_by_year);
    const wins: Record<string, number> = {};
    YEAR_MODELS.forEach((m) => (wins[m] = 0));
    years.forEach((row) => {
      const best = YEAR_MODELS.reduce((a, b) => (row[b] < row[a] ? b : a));
      wins[best] += 1;
    });
    return (
      "By calendar year (" + years.length + " years), the lowest QLIKE went to " +
      YEAR_MODELS.map((m) => MODEL_NAMES[m] + " " + wins[m]).join(", ") + "."
    );
  }, [evaln]);

  const btText = useMemo(() => {
    if (!bt) return "";
    const s = Object.values(bt.strategies);
    const dd = s.filter((v) => v.max_drawdown > bt.buy_and_hold.max_drawdown).length;
    const sh = s.filter((v) => v.sharpe > bt.buy_and_hold.sharpe).length;
    return (
      "Max drawdown smaller than buy-and-hold in " + dd + " of " + s.length +
      " variants; Sharpe higher in " + sh + " of " + s.length + "."
    );
  }, [bt]);

  const sv = latest?.regime_state_median_vol_ann;

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100">
      <Head>
        <title>Volatility Intelligence Platform</title>
      </Head>
      <main className="max-w-5xl mx-auto px-4 py-8 space-y-6">
        <header className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h1 className="text-2xl font-bold">Volatility Intelligence Platform</h1>
            <p className="text-sm text-gray-400">
              Nifty 50: 5-session volatility forecasts (HAR-RV, GARCH, EWMA), walk-forward, with a volatility-targeting overlay.
            </p>
          </div>
          <div className="text-xs text-gray-400 text-right">
            <div>API: {api}</div>
            <button onClick={load} className="mt-1 rounded border border-gray-700 px-3 py-1 hover:bg-gray-800">
              Refresh
            </button>
            {stamp && <div className="mt-1">Fetched at {stamp}</div>}
          </div>
        </header>

        {err && (
          <div className="rounded border border-red-800 bg-red-950/50 p-3 text-sm text-red-200">
            Could not load results: {err}. If the API just woke up (free tier), wait 30 seconds and press Refresh.
          </div>
        )}

        {latest && (
          <Card title={"Latest forecast: next " + latest.horizon_sessions + " sessions after " + latest.as_of}>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <div><div className="text-xs text-gray-400">HAR-RV</div><div className="text-xl">{pct(latest.har_vol_ann)}</div></div>
              <div><div className="text-xs text-gray-400">GARCH(1,1)-t</div><div className="text-xl">{pct(latest.garch_vol_ann)}</div></div>
              <div><div className="text-xs text-gray-400">Realised, last 5 sessions</div><div className="text-xl">{pct(latest.realized_5d_vol_ann)}</div></div>
              <div><div className="text-xs text-gray-400">Realised, last 22 sessions</div><div className="text-xl">{pct(latest.realized_22d_vol_ann)}</div></div>
            </div>
            <p className="text-sm text-gray-300 mt-3">
              Regime: <b>{latest.regime}</b> (P = {num(latest.p_high_regime)}).
              {sv && sv.length === 2
                ? " The two fitted HMM states have median volatility " + pct(sv[0]) + " (low) and " + pct(sv[1]) + " (high). They are fitted states, not fixed volatility bands."
                : ""}
            </p>
          </Card>
        )}

        <Card title="Forecast vs realised volatility (annualised)">
          <VolChart rows={hist} />
        </Card>

        {evaln && (
          <Card title="Forecast accuracy (QLIKE, lower is better)">
            <p className="text-xs text-gray-400 mb-3">
              {evaln.n_origins} walk-forward forecasts, {evaln.oos_range[0]} to {evaln.oos_range[1]}. DM t below 0 means HAR has the lower loss; |t| above 1.96 is significant at 5%.
            </p>
            <div className="overflow-x-auto">
              <table className="text-sm">
                <thead><tr><th className={th}>Model</th><th className={th}>QLIKE</th><th className={th}>RMSE (log var)</th><th className={th}>DM t vs HAR</th></tr></thead>
                <tbody>
                  {Object.entries(evaln.models).map(([k, m]) => (
                    <tr key={k} className={k === bestModel ? "text-blue-300" : ""}>
                      <td className={td}>{MODEL_NAMES[k] || k}</td>
                      <td className={td}>{num(m.qlike, 4)}</td>
                      <td className={td}>{num(m.rmse_log, 4)}</td>
                      <td className={td}>{m.dm_t_vs_har == null ? "-" : num(m.dm_t_vs_har, 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-sm text-gray-300 mt-3">Lowest average QLIKE: {MODEL_NAMES[bestModel] || bestModel}. {yearsText}</p>
          </Card>
        )}

        {bt && (
          <Card title="Volatility-targeting overlay vs buy-and-hold">
            <p className="text-xs text-gray-400 mb-3">
              {bt.period[0]} to {bt.period[1]}, {bt.n_days} days. Weight = min(1, target vol / forecast vol), no leverage, rest in cash at {pct(bt.config?.rf_annual_assumption, 2)} (assumption), cost {pct(bt.config?.cost_per_turnover, 2)} per unit of turnover.
            </p>
            <div className="overflow-x-auto">
              <table className="text-sm">
                <thead><tr><th className={th}>Strategy</th><th className={th}>Sharpe</th><th className={th}>Return</th><th className={th}>Vol</th><th className={th}>Max DD</th><th className={th}>Turnover/yr</th><th className={th}>Sharpe diff 95% CI</th></tr></thead>
                <tbody>
                  <tr className="text-gray-100">
                    <td className={td}>Buy and hold</td><td className={td}>{num(bt.buy_and_hold.sharpe)}</td><td className={td}>{pct(bt.buy_and_hold.ann_return)}</td><td className={td}>{pct(bt.buy_and_hold.ann_vol)}</td><td className={td}>{pct(bt.buy_and_hold.max_drawdown)}</td><td className={td}>0</td><td className={td}>-</td>
                  </tr>
                  {Object.entries(bt.strategies).map(([k, s]) => (
                    <tr key={k} className="text-gray-300">
                      <td className={td}>{k}</td><td className={td}>{num(s.sharpe)}</td><td className={td}>{pct(s.ann_return)}</td><td className={td}>{pct(s.ann_vol)}</td><td className={td}>{pct(s.max_drawdown)}</td><td className={td}>{num(s.annual_turnover, 1)}</td>
                      <td className={td}>[{num(s.sharpe_diff_vs_bh_ci95[0], 2)}, {num(s.sharpe_diff_vs_bh_ci95[1], 2)}]</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-sm text-gray-300 mt-3">{btText}</p>
          </Card>
        )}

        <footer className="text-xs text-gray-500 leading-relaxed">
          The volatility proxy uses daily OHLC only (no intraday data). The HMM filter uses data up to each day; its parameters are refit every{" "}
          {evaln?.config?.refit_hmm ?? "n/a"} sessions on past data. Forecasts for 5-session horizons overlap, so significance tests use Newey-West errors.{" "}
          {yearsText} Educational project. {latest?.note}
          {latest?.run_utc ? " Results run at " + latest.run_utc + "." : ""}
        </footer>
      </main>
    </div>
  );
}
