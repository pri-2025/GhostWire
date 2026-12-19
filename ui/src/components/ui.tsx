import type { ReactNode } from "react";

export function fmt(value: unknown, digits = 4): string {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value.toFixed(digits);
  }
  return "—";
}

export function pct(value: unknown, digits = 2): string {
  if (typeof value === "number" && Number.isFinite(value)) {
    return `${(value * 100).toFixed(digits)}%`;
  }
  return "—";
}

export function money(value: unknown): string {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value.toLocaleString(undefined, { maximumFractionDigits: 2 });
  }
  return "—";
}

export function shortHash(value: string | null | undefined, size = 10): string {
  if (!value) return "—";
  return value.length > size ? `${value.slice(0, size)}…` : value;
}

export function when(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
}

export function VerdictBadge({ verdict }: { verdict: string }) {
  const styles: Record<string, string> = {
    APPROVE: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
    REVIEW: "border-amber-500/40 bg-amber-500/10 text-amber-300",
    BLOCK: "border-rose-500/40 bg-rose-500/10 text-rose-300",
    OPEN: "border-sky-500/40 bg-sky-500/10 text-sky-300",
    APPROVED: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
    REJECTED: "border-slate-500/50 bg-slate-500/10 text-slate-300",
    CASE_APPROVE: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
  };
  const cls =
    styles[verdict] ?? "border-slate-600 bg-slate-800 text-slate-300";
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide ${cls}`}
    >
      {verdict}
    </span>
  );
}

export function Panel({
  title,
  actions,
  children,
  className = "",
}: {
  title?: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`panel ${className}`}>
      {(title || actions) && (
        <div className="panel-head">
          <h2 className="panel-title">{title}</h2>
          {actions}
        </div>
      )}
      <div>{children}</div>
    </section>
  );
}

export function StatCard({
  label,
  value,
  hint,
  tone = "default",
}: {
  label: string;
  value: ReactNode;
  hint?: string;
  tone?: "default" | "good" | "warn" | "bad";
}) {
  const tones: Record<string, string> = {
    default: "text-slate-100",
    good: "text-emerald-300",
    warn: "text-amber-300",
    bad: "text-rose-300",
  };
  return (
    <div className="panel px-4 py-3.5">
      <div className="kpi-label">{label}</div>
      <div className={`kpi-value ${tones[tone]}`}>{value}</div>
      {hint && <div className="mt-1 text-xs text-slate-500">{hint}</div>}
    </div>
  );
}

export function ErrorBanner({ message }: { message: string | null }) {
  if (!message) return null;
  return (
    <div className="mb-4 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-200">
      {message}
    </div>
  );
}

export function Spinner() {
  return (
    <span className="inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-slate-500 border-t-emerald-300" />
  );
}

export function asNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}
