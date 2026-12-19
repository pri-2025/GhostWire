import { useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, errorMessage } from "../api";
import type { AttackLabResult } from "../types";
import {
  ErrorBanner,
  Panel,
  Spinner,
  StatCard,
  fmt,
  pct,
} from "../components/ui";

interface LabStatus {
  ready: boolean;
  samples_path: string;
  samples_artifact_exists: boolean;
  prepared_data_exists: boolean;
}

function parseNumbers(text: string): number[] {
  return text
    .split(",")
    .map((value) => Number(value.trim()))
    .filter((value) => Number.isFinite(value) && value > 0);
}

export default function AttackLab() {
  const [attackType, setAttackType] = useState<"hsj" | "pgd">("pgd");
  const [samples, setSamples] = useState("6");
  const [budgets, setBudgets] = useState("5,10");
  const [epsilons, setEpsilons] = useState("0.1,0.2,0.35");
  const [workers, setWorkers] = useState("4");
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<AttackLabResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<LabStatus | null>(null);

  useEffect(() => {
    api<LabStatus>("/v1/attack-lab/status")
      .then(setStatus)
      .catch(() => setStatus(null));
  }, []);

  async function runAttack() {
    setRunning(true);
    setError(null);
    try {
      const body = {
        attack_type: attackType,
        samples: Number(samples) || 15,
        budgets: parseNumbers(budgets).map((value) => Math.round(value)),
        epsilons: parseNumbers(epsilons),
        workers: Number(workers) || 4,
      };
      const data = await api<AttackLabResult>("/v1/attack-lab/run", {
        method: "POST",
        body,
      });
      setResult(data);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setRunning(false);
    }
  }

  const chartData = useMemo(
    () =>
      (result?.points ?? []).map((point) => ({
        x: point.x,
        off: point.off.asr_detected * 100,
        on: point.on.asr_detected * 100,
      })),
    [result],
  );

  const headline = result?.headline ?? null;

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Attack Lab</h1>
        <p className="mt-1 text-sm text-slate-400">
          Craft a PGD or HopSkipJump evasion live and compare attack success with
          defences OFF versus ON (query monitor + any-member ensemble fusion).
        </p>
      </div>

      <ErrorBanner message={error} />

      <Panel title="Experiment">
        <div className="grid gap-3 p-5 sm:grid-cols-2 lg:grid-cols-6">
          <label className="text-xs text-slate-400">
            Attack
            <select
              className="input mt-1 w-full"
              value={attackType}
              onChange={(event) =>
                setAttackType(event.target.value === "pgd" ? "pgd" : "hsj")
              }
            >
              <option value="hsj">HopSkipJump (black-box)</option>
              <option value="pgd">PGD (white-box MLP, transfer)</option>
            </select>
          </label>
          <label className="text-xs text-slate-400">
            Samples
            <input
              className="input mt-1 w-full"
              type="number"
              min={1}
              max={100}
              value={samples}
              onChange={(event) => setSamples(event.target.value)}
            />
          </label>
          {attackType === "hsj" ? (
            <label className="text-xs text-slate-400">
              Query budgets
              <input
                className="input mt-1 w-full"
                value={budgets}
                onChange={(event) => setBudgets(event.target.value)}
              />
            </label>
          ) : (
            <label className="text-xs text-slate-400">
              Epsilons
              <input
                className="input mt-1 w-full"
                value={epsilons}
                onChange={(event) => setEpsilons(event.target.value)}
              />
            </label>
          )}
          <label className="text-xs text-slate-400">
            Workers
            <input
              className="input mt-1 w-full"
              type="number"
              min={1}
              max={8}
              value={workers}
              onChange={(event) => setWorkers(event.target.value)}
            />
          </label>
          <div className="flex items-end sm:col-span-2 lg:col-span-2">
            <button
              className="btn btn-primary w-full"
              onClick={() => void runAttack()}
              disabled={running}
              type="button"
            >
              {running && <Spinner />}
              {running ? "Running attack…" : "Run attack"}
            </button>
          </div>
        </div>
        <div className="border-t border-slate-800 px-5 py-3 text-xs text-slate-500">
          {status
            ? status.samples_artifact_exists
              ? `Attack samples ready (${status.samples_path}).`
              : status.prepared_data_exists
                ? "Sample artifact will be built on the first run from prepared data."
                : "No prepared data found. Run the demo seed first."
            : "Attack-lab status unavailable."}
          {" "}PGD is fast. HopSkipJump is a black-box attack and takes about
          5 seconds per sample per query budget.
        </div>
      </Panel>

      {result && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
            <StatCard
              label="ASR · defences OFF"
              value={pct(headline?.off.asr_detected)}
              tone="bad"
              hint="Weighted ensemble threshold only"
            />
            <StatCard
              label="ASR · defences ON"
              value={pct(headline?.on.asr_detected)}
              tone="good"
              hint="Query monitor + any-member fusion"
            />
            <StatCard label="Samples attacked" value={result.samples} />
            <StatCard
              label="Detected before attack"
              value={result.detected_before}
            />
            <StatCard
              label="Runtime"
              value={`${fmt(result.elapsed_seconds, 2)}s`}
              hint={`${result.attack_type.toUpperCase()} · ${result.x_label}`}
            />
          </div>

          <Panel title={`Attack success vs ${result.x_label.toLowerCase()}`}>
            <div className="h-72 p-4">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 8, right: 20, bottom: 8, left: 0 }}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="x"
                    tick={{ fill: "#94a3b8", fontSize: 11 }}
                    stroke="#334155"
                    label={{
                      value: result.x_label,
                      position: "insideBottom",
                      offset: -4,
                      fill: "#64748b",
                      fontSize: 11,
                    }}
                  />
                  <YAxis
                    domain={[0, 100]}
                    tickFormatter={(value: number) => `${value}%`}
                    tick={{ fill: "#94a3b8", fontSize: 11 }}
                    stroke="#334155"
                  />
                  <Tooltip
                    contentStyle={{
                      background: "#0f172a",
                      border: "1px solid #334155",
                      borderRadius: 8,
                      color: "#e2e8f0",
                      fontSize: 12,
                    }}
                    formatter={(value: number, name: string) => [
                      `${fmt(value, 1)}%`,
                      name === "off" ? "Defences OFF" : "Defences ON",
                    ]}
                  />
                  <Legend
                    formatter={(value: string) =>
                      value === "off" ? "Defences OFF" : "Defences ON"
                    }
                    wrapperStyle={{ fontSize: 12, color: "#cbd5e1" }}
                  />
                  <Line
                    type="monotone"
                    dataKey="off"
                    stroke="#fb7185"
                    strokeWidth={2}
                    dot={{ r: 3 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="on"
                    stroke="#34d399"
                    strokeWidth={2}
                    dot={{ r: 3 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="border-t border-slate-800 px-4 py-3 text-xs text-slate-500">
              <div>
                <span className="font-semibold text-slate-400">OFF:</span>{" "}
                {result.definitions.off}
              </div>
              <div className="mt-1">
                <span className="font-semibold text-slate-400">ON:</span>{" "}
                {result.definitions.on}
              </div>
              <div className="mt-1">{result.evaluation_path}</div>
            </div>
          </Panel>

          <Panel title="Points">
            <div className="overflow-x-auto">
              <table className="table-base">
                <thead>
                  <tr>
                    <th>Value</th>
                    <th className="text-right">Queries / sample</th>
                    <th className="text-right">ASR OFF</th>
                    <th className="text-right">ASR ON</th>
                    <th className="text-right">Monitor flagged</th>
                    <th className="text-right">Evasions OFF / ON</th>
                  </tr>
                </thead>
                <tbody>
                  {result.points.map((point) => (
                    <tr key={point.x}>
                      <td className="tabular-nums">{point.x}</td>
                      <td className="text-right tabular-nums">
                        {fmt(point.queries_per_sample, 1)}
                      </td>
                      <td className="text-right tabular-nums text-rose-300">
                        {pct(point.off.asr_detected)}
                      </td>
                      <td className="text-right tabular-nums text-emerald-300">
                        {pct(point.on.asr_detected)}
                      </td>
                      <td className="text-right tabular-nums">
                        {point.on.monitor_flagged_samples}
                      </td>
                      <td className="text-right tabular-nums">
                        {point.off.evasions} / {point.on.evasions}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </>
      )}
    </div>
  );
}
