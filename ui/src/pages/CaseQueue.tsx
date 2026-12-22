import { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, errorMessage } from "../api";
import type { CaseDetail, CaseSummary, CopilotAdvisory } from "../types";
import {
  ErrorBanner,
  Panel,
  Spinner,
  VerdictBadge,
  fmt,
  money,
  when,
} from "../components/ui";

const FILTERS = ["ALL", "OPEN", "APPROVED", "REJECTED"];

export default function CaseQueue() {
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [filter, setFilter] = useState("ALL");
  const [selected, setSelected] = useState<CaseDetail | null>(null);
  const [copilot, setCopilot] = useState<CopilotAdvisory | null>(null);
  const [copilotError, setCopilotError] = useState<string | null>(null);
  const [copilotLoading, setCopilotLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [note, setNote] = useState("");
  const [acting, setActing] = useState(false);

  const loadCases = useCallback(async (status: string) => {
    try {
      const query = status === "ALL" ? "" : `?status=${status}`;
      const data = await api<CaseSummary[]>(`/v1/cases${query}`);
      setCases(data);
      setError(null);
    } catch (err) {
      setError(errorMessage(err));
    }
  }, []);

  useEffect(() => {
    void loadCases(filter);
  }, [filter, loadCases]);

  async function openCase(id: number) {
    setLoading(true);
    setCopilot(null);
    setCopilotError(null);
    try {
      const detail = await api<CaseDetail>(`/v1/cases/${id}`);
      setSelected(detail);
      setNote("");
      setError(null);
    } catch (err) {
      setError(errorMessage(err));
      setLoading(false);
      return;
    } finally {
      setLoading(false);
    }
    setCopilotLoading(true);
    try {
      const advisory = await api<CopilotAdvisory>(`/v1/cases/${id}/copilot`);
      setCopilot(advisory);
    } catch (err) {
      setCopilotError(errorMessage(err));
    } finally {
      setCopilotLoading(false);
    }
  }

  async function act(action: "approve" | "reject") {
    if (!selected) return;
    setActing(true);
    try {
      const updated = await api<CaseDetail>(
        `/v1/cases/${selected.id}/${action}`,
        { method: "POST", body: { note: note.trim() ? note.trim() : null } },
      );
      setSelected(updated);
      await loadCases(filter);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setActing(false);
    }
  }

  const shapData =
    selected?.shap.contributions.slice(0, 8).map((item) => ({
      feature: item.feature,
      contribution: item.contribution,
      value: item.value,
    })) ?? [];

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Case Queue</h1>
        <p className="mt-1 text-sm text-slate-400">
          REVIEW and BLOCK decisions create cases. Each case carries a SHAP
          explanation and stores analyst feedback for retraining.
        </p>
      </div>

      <ErrorBanner message={error} />

      <div className="grid gap-5 lg:grid-cols-[1fr_1.25fr]">
        <Panel
          title="Cases"
          actions={
            <div className="flex gap-1">
              {FILTERS.map((item) => (
                <button
                  key={item}
                  className={`rounded-md px-2 py-1 text-[11px] font-semibold uppercase tracking-wide transition ${
                    filter === item
                      ? "bg-emerald-500/15 text-emerald-200 ring-1 ring-emerald-500/40"
                      : "text-slate-400 hover:bg-slate-800"
                  }`}
                  onClick={() => setFilter(item)}
                  type="button"
                >
                  {item}
                </button>
              ))}
            </div>
          }
        >
          <div className="max-h-[65vh] overflow-auto">
            <table className="table-base">
              <thead>
                <tr>
                  <th>Case</th>
                  <th>Verdict</th>
                  <th>Status</th>
                  <th className="text-right">Amount</th>
                  <th className="text-right">Score</th>
                  <th>Created</th>
                </tr>
              </thead>
              <tbody>
                {cases.length === 0 && (
                  <tr>
                    <td colSpan={6} className="py-8 text-center text-slate-500">
                      No cases for this filter.
                    </td>
                  </tr>
                )}
                {cases.map((item) => (
                  <tr
                    key={item.id}
                    className={`cursor-pointer ${
                      selected?.id === item.id ? "bg-emerald-500/5" : ""
                    }`}
                    onClick={() => void openCase(item.id)}
                  >
                    <td>
                      <span className="font-medium text-slate-100">
                        #{item.id}
                      </span>
                      <div className="mono text-slate-500">{item.name_orig}</div>
                    </td>
                    <td>
                      <VerdictBadge verdict={item.verdict} />
                    </td>
                    <td>
                      <VerdictBadge verdict={item.status} />
                    </td>
                    <td className="text-right tabular-nums">{money(item.amount)}</td>
                    <td className="text-right tabular-nums">{fmt(item.score, 4)}</td>
                    <td className="whitespace-nowrap text-xs text-slate-400">
                      {when(item.created_at)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>

        <Panel
          title={selected ? `Case #${selected.id}` : "Case detail"}
          actions={loading ? <Spinner /> : null}
        >
          {!selected && (
            <div className="px-5 py-10 text-center text-sm text-slate-500">
              Select a case to view its SHAP explanation and decide.
            </div>
          )}
          {selected && (
            <div className="space-y-5 p-5">
              <div className="flex flex-wrap items-center gap-2">
                <VerdictBadge verdict={selected.verdict} />
                <VerdictBadge verdict={selected.status} />
                <span className="text-xs text-slate-400">
                  score {fmt(selected.score, 4)} · amount {money(selected.amount)} ·{" "}
                  {selected.type}
                </span>
              </div>

              <div>
                <div className="mb-2 flex items-center justify-between">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    SHAP — top contributing features
                  </h3>
                  <span className="text-[11px] text-slate-500">
                    {selected.shap.space ?? "model margin"} · base{" "}
                    {fmt(selected.shap.base_value, 4)}
                  </span>
                </div>
                {!selected.shap.available ? (
                  <div className="text-sm text-slate-500">
                    {selected.shap.reason ?? "Explanation not available."}
                  </div>
                ) : (
                  <div className="h-64 rounded-lg border border-slate-800 bg-slate-950/60 p-2">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={shapData}
                        layout="vertical"
                        margin={{ top: 6, right: 18, bottom: 6, left: 12 }}
                      >
                        <XAxis
                          type="number"
                          tick={{ fill: "#94a3b8", fontSize: 11 }}
                          stroke="#334155"
                        />
                        <YAxis
                          type="category"
                          dataKey="feature"
                          width={150}
                          tick={{ fill: "#cbd5e1", fontSize: 11 }}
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
                          formatter={(value: number) => fmt(value, 4)}
                        />
                        <Bar dataKey="contribution" radius={[0, 4, 4, 0]}>
                          {shapData.map((entry) => (
                            <Cell
                              key={entry.feature}
                              fill={
                                entry.contribution >= 0 ? "#fb7185" : "#34d399"
                              }
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                )}
                <p className="mt-1 text-[11px] text-slate-500">
                  Positive (rose) pushes toward fraud; negative (emerald) pushes
                  toward legitimate.
                </p>
              </div>

              <div className="rounded-lg border border-sky-500/30 bg-sky-500/5 p-4">
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-sky-300">
                    AI summary (advisory)
                  </h3>
                  <div className="flex flex-wrap items-center gap-2">
                    {copilot?.memo_flagged && (
                      <span className="rounded-full border border-rose-500/50 bg-rose-500/15 px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-rose-200">
                        memo flagged
                      </span>
                    )}
                    {copilot?.output && (
                      <span className="rounded-full border border-slate-600 bg-slate-900 px-2.5 py-0.5 text-[11px] text-slate-300">
                        {copilot.provider} · {copilot.model}
                      </span>
                    )}
                  </div>
                </div>
                <div className="mb-3 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
                  <span className="font-semibold uppercase tracking-wide">
                    Recommended action from detector
                  </span>
                  <span className="ml-2 font-mono text-sm font-semibold">
                    {copilot?.recommended_action ?? selected.verdict}
                  </span>
                  <div className="mt-0.5 text-[11px] text-emerald-300/80">
                    Taken from the model decision ({copilot?.recommendation_source ?? "detector"}),
                    never from LLM text. The copilot is advisory only and cannot change a verdict.
                  </div>
                </div>
                {copilotLoading && (
                  <div className="text-sm text-slate-400">Generating advisory summary…</div>
                )}
                {copilotError && (
                  <div className="text-sm text-rose-300">{copilotError}</div>
                )}
                {!copilotLoading && !copilotError && copilot && (
                  <div className="space-y-3 text-xs text-slate-300">
                    {copilot.output.raw_output !== undefined ? (
                      <div className="rounded-md border border-amber-500/40 bg-amber-500/10 p-2 text-amber-200">
                        <div className="mb-1 font-semibold uppercase tracking-wide">
                          Unvalidated model output
                        </div>
                        <div className="whitespace-pre-wrap">{copilot.output.raw_output}</div>
                      </div>
                    ) : (
                      <>
                        <div>
                          <div className="mb-1 font-semibold uppercase tracking-wide text-slate-400">
                            Summary
                          </div>
                          <div className="text-slate-200">{copilot.output.summary}</div>
                        </div>
                        {copilot.output.key_risk_factors && (
                          <div>
                            <div className="mb-1 font-semibold uppercase tracking-wide text-slate-400">
                              Key risk factors
                            </div>
                            <ul className="list-disc space-y-0.5 pl-5">
                              {copilot.output.key_risk_factors.map((item, index) => (
                                <li key={index}>{item}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                        {copilot.output.suggested_questions && (
                          <div>
                            <div className="mb-1 font-semibold uppercase tracking-wide text-slate-400">
                              Suggested analyst questions
                            </div>
                            <ul className="list-disc space-y-0.5 pl-5">
                              {copilot.output.suggested_questions.map((item, index) => (
                                <li key={index}>{item}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                        {copilot.output.draft_sar_narrative && (
                          <div>
                            <div className="mb-1 font-semibold uppercase tracking-wide text-slate-400">
                              Draft SAR narrative
                            </div>
                            <div className="whitespace-pre-wrap rounded-md border border-slate-800 bg-slate-950/60 p-2">
                              {copilot.output.draft_sar_narrative}
                            </div>
                          </div>
                        )}
                      </>
                    )}
                    <div className="flex flex-wrap gap-1.5 text-[11px]">
                      {copilot.layers.detector?.flagged && (
                        <span className="rounded-md border border-rose-500/40 bg-rose-500/10 px-2 py-0.5 text-rose-200">
                          memo withheld: injection detector flagged
                        </span>
                      )}
                      {copilot.layers.sanitise?.changed && (
                        <span className="rounded-md border border-slate-700 bg-slate-800/60 px-2 py-0.5">
                          memo sanitised
                        </span>
                      )}
                      {copilot.layers.fallback?.used && (
                        <span className="rounded-md border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-amber-200">
                          deterministic fallback used
                        </span>
                      )}
                    </div>
                  </div>
                )}
              </div>

              <div>
                <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Transaction
                </h3>
                <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 rounded-lg border border-slate-800 bg-slate-950/50 p-3 text-xs sm:grid-cols-3">
                  {Object.entries(selected.transaction).map(([key, value]) => (
                    <div key={key}>
                      <span className="text-slate-500">{key}: </span>
                      <span className="text-slate-200">
                        {typeof value === "number" ? fmt(value, 2) : String(value)}
                      </span>
                    </div>
                  ))}
                </div>
                {selected.decision.reasons && (
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {selected.decision.reasons.map((reason) => (
                      <span
                        key={reason}
                        className="rounded-md border border-slate-700 bg-slate-800/60 px-2 py-0.5 text-[11px] text-slate-300"
                      >
                        {reason}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              {selected.feedback && (
                <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-3 text-xs text-slate-300">
                  <span className="font-semibold uppercase tracking-wide text-slate-400">
                    Stored feedback
                  </span>
                  <div className="mt-1">
                    action: {String(selected.feedback.action ?? "—")} · note:{" "}
                    {String(selected.feedback.note ?? "—")}
                  </div>
                </div>
              )}

              {selected.status === "OPEN" && (
                <div className="space-y-2">
                  <textarea
                    className="input min-h-[64px] w-full"
                    placeholder="Analyst note (stored with the feedback)"
                    value={note}
                    onChange={(event) => setNote(event.target.value)}
                  />
                  <div className="flex gap-2">
                    <button
                      className="btn btn-primary"
                      onClick={() => void act("approve")}
                      disabled={acting}
                      type="button"
                    >
                      {acting && <Spinner />}
                      Approve case
                    </button>
                    <button
                      className="btn btn-danger"
                      onClick={() => void act("reject")}
                      disabled={acting}
                      type="button"
                    >
                      Reject case
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
}
