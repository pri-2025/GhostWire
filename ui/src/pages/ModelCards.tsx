import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, errorMessage } from "../api";
import type { ModelCards as ModelCardsData } from "../types";
import {
  ErrorBanner,
  Panel,
  Spinner,
  asNumber,
  asRecord,
  fmt,
  pct,
} from "../components/ui";

const CHART_COLORS = ["#34d399", "#60a5fa", "#f59e0b", "#fb7185", "#a78bfa"];

function tooltipStyle() {
  return {
    background: "#0f172a",
    border: "1px solid #334155",
    borderRadius: 8,
    color: "#e2e8f0",
    fontSize: 12,
  };
}

export default function ModelCards() {
  const [cards, setCards] = useState<ModelCardsData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [attackTarget, setAttackTarget] = useState("ensemble");

  useEffect(() => {
    api<ModelCardsData>("/v1/models/cards")
      .then((data) => {
        setCards(data);
        setError(null);
      })
      .catch((err: unknown) => setError(errorMessage(err)))
      .finally(() => setLoading(false));
  }, []);

  const detectors = cards?.baseline?.detectors ?? [];
  const attackPoints = cards?.attacks?.points ?? [];

  const baselineChart = useMemo(
    () =>
      detectors.map((item) => ({
        name: item.name,
        pr_auc: asNumber(item.test.pr_auc) ?? 0,
        recall: asNumber(item.test.recall) ?? 0,
      })),
    [detectors],
  );

  const targets = useMemo(() => {
    const set = new Set<string>();
    for (const point of attackPoints) {
      if (typeof point.target === "string") set.add(point.target);
    }
    return Array.from(set);
  }, [attackPoints]);

  const hsjByBudget = useMemo(() => {
    const budgets = new Map<number, Record<string, number | string>>();
    for (const point of attackPoints) {
      if (point.attack !== "hopskipjump_lgbm") continue;
      const label = typeof point.budget === "string" ? point.budget : "";
      const match = /queries=(\d+)/.exec(label);
      if (!match) continue;
      const x = Number(match[1]);
      const row = budgets.get(x) ?? { x };
      const asr = asNumber(point.asr_detected);
      if (asr !== null && typeof point.target === "string") {
        row[point.target] = asr * 100;
      }
      budgets.set(x, row);
    }
    return Array.from(budgets.values()).sort(
      (a, b) => Number(a.x) - Number(b.x),
    );
  }, [attackPoints]);

  const hsjTargets = useMemo(() => {
    const set = new Set<string>();
    for (const point of attackPoints) {
      if (point.attack === "hopskipjump_lgbm" && typeof point.target === "string") {
        set.add(point.target);
      }
    }
    return Array.from(set);
  }, [attackPoints]);

  const selectedPoints = useMemo(
    () => attackPoints.filter((point) => point.target === attackTarget),
    [attackPoints, attackTarget],
  );

  const defenceRows = useMemo(() => {
    const before = asRecord(cards?.defence?.before);
    const after = asRecord(cards?.defence?.after);
    if (!Object.keys(before).length && !Object.keys(after).length) return [];
    const rows = [
      { label: "Before", record: before },
      { label: "After", record: after },
    ];
    return rows.map(({ label, record }) => {
      const test = asRecord(record.test);
      const attack = asRecord(record.attack);
      return {
        label,
        threshold: asNumber(record.threshold),
        pr_auc: asNumber(test.pr_auc),
        recall: asNumber(test.recall),
        precision: asNumber(test.precision),
        fpr: asNumber(test.realised_fpr),
        cost_per_1k: asNumber(test.cost_per_1k),
        asr_detected: asNumber(attack.asr_detected),
      };
    });
  }, [cards]);

  const defenceChart = useMemo(
    () =>
      defenceRows.length === 2
        ? [
            {
              metric: "Recall",
              before: (defenceRows[0].recall ?? 0) * 100,
              after: (defenceRows[1].recall ?? 0) * 100,
            },
            {
              metric: "ASR",
              before: (defenceRows[0].asr_detected ?? 0) * 100,
              after: (defenceRows[1].asr_detected ?? 0) * 100,
            },
          ]
        : [],
    [defenceRows],
  );

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Model Cards</h1>
        <p className="mt-1 text-sm text-slate-400">
          Metrics read directly from <span className="mono">results/*.json</span>{" "}
          through the API: baseline detection, attack success, and the defence
          comparison.
        </p>
      </div>

      <ErrorBanner message={error} />

      {loading && (
        <div className="flex items-center gap-2 text-sm text-slate-400">
          <Spinner /> Loading model cards…
        </div>
      )}

      {cards && (
        <>
          <div className="flex flex-wrap gap-2 text-[11px]">
            {Object.entries(cards.files_present ?? {}).map(([name, present]) => (
              <span
                key={name}
                className={`rounded-full border px-2.5 py-0.5 ${
                  present
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                    : "border-slate-700 bg-slate-900 text-slate-500"
                }`}
              >
                {name}: {present ? "present" : "missing"}
              </span>
            ))}
          </div>

          <Panel title="Baseline detection (test split)">
            <div className="overflow-x-auto">
              <table className="table-base">
                <thead>
                  <tr>
                    <th>Detector</th>
                    <th className="text-right">PR-AUC</th>
                    <th className="text-right">ROC-AUC</th>
                    <th className="text-right">Recall</th>
                    <th className="text-right">Precision</th>
                    <th className="text-right">FPR</th>
                    <th className="text-right">Recall @ FPR</th>
                    <th className="text-right">Cost / 1k</th>
                  </tr>
                </thead>
                <tbody>
                  {detectors.map((item) => {
                    const test = item.test;
                    const raf = asRecord(test.recall_at_fpr);
                    return (
                      <tr key={item.name}>
                        <td className="font-medium text-slate-100">{item.name}</td>
                        <td className="text-right tabular-nums">
                          {fmt(test.pr_auc)}
                        </td>
                        <td className="text-right tabular-nums">
                          {fmt(test.roc_auc)}
                        </td>
                        <td className="text-right tabular-nums">
                          {fmt(test.recall)}
                        </td>
                        <td className="text-right tabular-nums">
                          {fmt(test.precision)}
                        </td>
                        <td className="text-right tabular-nums">
                          {fmt(test.realised_fpr)}
                        </td>
                        <td className="text-right tabular-nums text-xs">
                          {Object.entries(raf)
                            .map(([key, value]) => `${key}: ${fmt(value)}`)
                            .join(" · ") || "—"}
                        </td>
                        <td className="text-right tabular-nums">
                          {fmt(test.cost_per_1k, 2)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="h-60 border-t border-slate-800 p-4">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={baselineChart} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                  <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#334155" />
                  <YAxis
                    domain={[0, 1]}
                    tick={{ fill: "#94a3b8", fontSize: 11 }}
                    stroke="#334155"
                  />
                  <Tooltip contentStyle={tooltipStyle()} formatter={(value: number) => fmt(value, 4)} />
                  <Legend wrapperStyle={{ fontSize: 12, color: "#cbd5e1" }} />
                  <Bar dataKey="pr_auc" name="PR-AUC" fill="#34d399" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="recall" name="Recall" fill="#60a5fa" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Panel>

          {attackPoints.length > 0 && (
            <Panel
              title="Attack success rate"
              actions={
                <label className="text-xs text-slate-400">
                  Target{" "}
                  <select
                    className="input ml-1 py-1"
                    value={attackTarget}
                    onChange={(event) => setAttackTarget(event.target.value)}
                  >
                    {targets.map((target) => (
                      <option key={target} value={target}>
                        {target}
                      </option>
                    ))}
                  </select>
                </label>
              }
            >
              {hsjByBudget.length > 0 && (
                <div className="h-64 border-b border-slate-800 p-4">
                  <div className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-400">
                    HopSkipJump ASR vs query budget
                  </div>
                  <ResponsiveContainer width="100%" height="88%">
                    <LineChart data={hsjByBudget} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
                      <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                      <XAxis
                        dataKey="x"
                        tick={{ fill: "#94a3b8", fontSize: 11 }}
                        stroke="#334155"
                      />
                      <YAxis
                        domain={[0, 100]}
                        tickFormatter={(value: number) => `${value}%`}
                        tick={{ fill: "#94a3b8", fontSize: 11 }}
                        stroke="#334155"
                      />
                      <Tooltip
                        contentStyle={tooltipStyle()}
                        formatter={(value: number) => `${fmt(value, 1)}%`}
                      />
                      <Legend wrapperStyle={{ fontSize: 12, color: "#cbd5e1" }} />
                      {hsjTargets.map((target, index) => (
                        <Line
                          key={target}
                          type="monotone"
                          dataKey={target}
                          stroke={CHART_COLORS[index % CHART_COLORS.length]}
                          strokeWidth={2}
                          dot={{ r: 3 }}
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
              <div className="max-h-80 overflow-auto">
                <table className="table-base">
                  <thead>
                    <tr>
                      <th>Attack</th>
                      <th>Budget</th>
                      <th className="text-right">ASR detected</th>
                      <th className="text-right">ASR all</th>
                      <th className="text-right">Detected before</th>
                    </tr>
                  </thead>
                  <tbody>
                    {selectedPoints.map((point, index) => (
                      <tr key={`${String(point.attack)}-${String(point.budget)}-${index}`}>
                        <td className="text-slate-300">{String(point.attack ?? "—")}</td>
                        <td className="mono text-slate-400">
                          {String(point.budget ?? "—")}
                        </td>
                        <td className="text-right tabular-nums text-rose-300">
                          {pct(point.asr_detected)}
                        </td>
                        <td className="text-right tabular-nums">
                          {pct(point.asr_all)}
                        </td>
                        <td className="text-right tabular-nums text-slate-400">
                          {String(point.detected_before ?? "—")} /{" "}
                          {String(point.n_fraud ?? "—")}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          )}

          {defenceRows.length > 0 && (
            <Panel title="Defence comparison (adversarial training slice)">
              <div className="overflow-x-auto">
                <table className="table-base">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th className="text-right">Threshold</th>
                      <th className="text-right">Test PR-AUC</th>
                      <th className="text-right">Recall</th>
                      <th className="text-right">Precision</th>
                      <th className="text-right">FPR</th>
                      <th className="text-right">Cost / 1k</th>
                      <th className="text-right">ASR detected</th>
                    </tr>
                  </thead>
                  <tbody>
                    {defenceRows.map((row) => (
                      <tr key={row.label}>
                        <td className="font-medium text-slate-100">{row.label}</td>
                        <td className="text-right tabular-nums">
                          {fmt(row.threshold, 6)}
                        </td>
                        <td className="text-right tabular-nums">
                          {fmt(row.pr_auc)}
                        </td>
                        <td className="text-right tabular-nums">
                          {fmt(row.recall)}
                        </td>
                        <td className="text-right tabular-nums">
                          {fmt(row.precision)}
                        </td>
                        <td className="text-right tabular-nums">{fmt(row.fpr)}</td>
                        <td className="text-right tabular-nums">
                          {fmt(row.cost_per_1k, 2)}
                        </td>
                        <td className="text-right tabular-nums">
                          {pct(row.asr_detected)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {defenceChart.length > 0 && (
                <div className="h-60 border-t border-slate-800 p-4">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={defenceChart} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
                      <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                      <XAxis dataKey="metric" tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#334155" />
                      <YAxis
                        domain={[0, 100]}
                        tickFormatter={(value: number) => `${value}%`}
                        tick={{ fill: "#94a3b8", fontSize: 11 }}
                        stroke="#334155"
                      />
                      <Tooltip
                        contentStyle={tooltipStyle()}
                        formatter={(value: number) => `${fmt(value, 1)}%`}
                      />
                      <Legend wrapperStyle={{ fontSize: 12, color: "#cbd5e1" }} />
                      <Bar dataKey="before" name="Before" fill="#fb7185" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="after" name="After" fill="#34d399" radius={[4, 4, 0, 0]}>
                        {defenceChart.map((entry) => (
                          <Cell key={entry.metric} fill="#34d399" />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </Panel>
          )}
        </>
      )}
    </div>
  );
}
