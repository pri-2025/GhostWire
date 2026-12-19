import { useCallback, useEffect, useMemo, useState } from "react";
import { api, errorMessage } from "../api";
import type { TransactionDecision, TransactionSummary } from "../types";
import {
  ErrorBanner,
  Panel,
  Spinner,
  StatCard,
  VerdictBadge,
  fmt,
  money,
  when,
} from "../components/ui";

const POLL_MS = 3000;

function fmtScore(value: number): string {
  if (!Number.isFinite(value)) return "—";
  if (Math.abs(value) > 0 && Math.abs(value) < 0.001) return value.toExponential(2);
  return value.toFixed(4);
}

export default function LiveMonitor() {
  const [rows, setRows] = useState<TransactionSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [lastUpdate, setLastUpdate] = useState<string>("");
  const [sending, setSending] = useState(false);
  const [lastDecision, setLastDecision] = useState<TransactionDecision | null>(null);

  const load = useCallback(async () => {
    try {
      const data = await api<TransactionSummary[]>("/v1/transactions?limit=80");
      setRows(data);
      setError(null);
      setLastUpdate(new Date().toLocaleTimeString());
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
    const timer = window.setInterval(() => {
      void load();
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [load]);

  async function sendSample() {
    setSending(true);
    try {
      const suffix = Math.random().toString(36).slice(2, 8);
      const amount = Math.round((50 + Math.random() * 2500) * 100) / 100;
      const balance = amount + 1000;
      const payload = {
        step: 500,
        type: "TRANSFER",
        amount,
        nameOrig: `C-ui-${suffix}`,
        oldbalanceOrg: balance,
        newbalanceOrig: balance - amount,
        nameDest: `C-dest-${suffix}`,
        oldbalanceDest: 0,
        newbalanceDest: amount,
      };
      const result = await api<TransactionDecision>("/v1/transactions", {
        method: "POST",
        body: payload,
        idempotencyKey: `ui-${suffix}`,
      });
      setLastDecision(result);
      await load();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSending(false);
    }
  }

  const stats = useMemo(() => {
    const counts = { APPROVE: 0, REVIEW: 0, BLOCK: 0 };
    let probing = 0;
    for (const row of rows) {
      if (row.verdict === "APPROVE") counts.APPROVE += 1;
      else if (row.verdict === "REVIEW") counts.REVIEW += 1;
      else counts.BLOCK += 1;
      if (row.monitor_flagged) probing += 1;
    }
    return { ...counts, probing };
  }, [rows]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Live Monitor</h1>
          <p className="mt-1 text-sm text-slate-400">
            Newest gateway transactions, polled from the API every 3 seconds.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <span className="text-xs text-slate-500">
            {loading ? "loading…" : lastUpdate ? `updated ${lastUpdate}` : ""}
          </span>
          <button className="btn btn-primary" onClick={sendSample} disabled={sending}>
            {sending && <Spinner />}
            Send sample transaction
          </button>
        </div>
      </div>

      <ErrorBanner message={error} />

      {lastDecision && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-3 text-sm">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-slate-400">Last submitted transaction</span>
            <span className="text-slate-300">#{lastDecision.transaction_id}</span>
            <VerdictBadge verdict={lastDecision.decision} />
            <span className="text-slate-400">
              score {fmtScore(lastDecision.score)} · threshold{" "}
              {fmtScore(lastDecision.threshold)}
            </span>
            {lastDecision.case_id !== null && (
              <span className="text-sky-300">case #{lastDecision.case_id}</span>
            )}
            {lastDecision.ledger_block_index !== null && (
              <span className="text-emerald-300">
                ledger block #{lastDecision.ledger_block_index}
              </span>
            )}
          </div>
        </div>
      )}

      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        <StatCard label="Transactions" value={rows.length} />
        <StatCard label="Approved" value={stats.APPROVE} tone="good" />
        <StatCard label="Review" value={stats.REVIEW} tone="warn" />
        <StatCard label="Blocked" value={stats.BLOCK} tone="bad" />
        <StatCard
          label="Probing alerts"
          value={stats.probing}
          tone={stats.probing > 0 ? "bad" : "default"}
        />
      </div>

      <Panel title="Transaction stream">
        <div className="overflow-x-auto">
          <table className="table-base">
            <thead>
              <tr>
                <th>Time</th>
                <th>ID</th>
                <th>Account</th>
                <th>Type</th>
                <th className="text-right">Amount</th>
                <th>Verdict</th>
                <th className="text-right">Score</th>
                <th className="text-right">Threshold</th>
                <th>Alert</th>
              </tr>
            </thead>
            <tbody>
              {rows.length === 0 && (
                <tr>
                  <td colSpan={9} className="py-8 text-center text-slate-500">
                    No transactions yet. Run the demo seed or send a sample
                    transaction.
                  </td>
                </tr>
              )}
              {rows.map((row) => (
                <tr key={row.id}>
                  <td className="whitespace-nowrap text-slate-400">
                    {when(row.created_at)}
                  </td>
                  <td className="text-slate-300">#{row.id}</td>
                  <td className="mono">{row.name_orig}</td>
                  <td className="text-slate-300">{row.type}</td>
                  <td className="text-right tabular-nums">{money(row.amount)}</td>
                  <td>
                    <VerdictBadge verdict={row.verdict} />
                  </td>
                  <td className="text-right tabular-nums">{fmtScore(row.score)}</td>
                  <td className="text-right tabular-nums text-slate-400">
                    {fmtScore(row.threshold)}
                  </td>
                  <td>
                    {row.monitor_flagged ? (
                      <span className="inline-flex items-center rounded-full border border-rose-500/40 bg-rose-500/10 px-2 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-rose-300">
                        probing
                      </span>
                    ) : (
                      <span className="text-slate-600">—</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="px-4 py-3 text-xs text-slate-500">
          Decision model version and hash are stored on every transaction; see
          the Ledger and Case Queue pages. Score values use the model's frozen
          threshold ({fmt(rows[0]?.threshold ?? null, 4)} on the latest row).
        </div>
      </Panel>
    </div>
  );
}
