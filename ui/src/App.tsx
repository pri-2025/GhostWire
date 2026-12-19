import { useEffect, useState } from "react";
import { NavLink, Outlet, Route, Routes } from "react-router-dom";
import { api, errorMessage, getApiKey, setApiKey } from "./api";
import type { AuthMe } from "./types";
import LiveMonitor from "./pages/LiveMonitor";
import CaseQueue from "./pages/CaseQueue";
import AttackLab from "./pages/AttackLab";
import Ledger from "./pages/Ledger";
import ModelCards from "./pages/ModelCards";

const NAV = [
  { to: "/", label: "Live Monitor", end: true },
  { to: "/cases", label: "Case Queue" },
  { to: "/attack-lab", label: "Attack Lab" },
  { to: "/ledger", label: "Ledger" },
  { to: "/models", label: "Model Cards" },
];

function NavLinks({ horizontal = false }: { horizontal?: boolean }) {
  return (
    <nav
      className={
        horizontal
          ? "flex gap-1 overflow-x-auto pb-1"
          : "flex flex-col gap-1 px-3 py-4"
      }
    >
      {NAV.map((item) => (
        <NavLink
          key={item.to}
          to={item.to}
          end={item.end}
          className={({ isActive }) =>
            [
              "whitespace-nowrap rounded-lg px-3 py-2 text-sm font-medium transition",
              isActive
                ? "bg-emerald-500/15 text-emerald-200 ring-1 ring-emerald-500/40"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-100",
            ].join(" ")
          }
        >
          {item.label}
        </NavLink>
      ))}
    </nav>
  );
}

function Layout() {
  const [keyInput, setKeyInput] = useState(getApiKey());
  const [appliedKey, setAppliedKey] = useState(getApiKey());
  const [me, setMe] = useState<AuthMe | null>(null);
  const [authError, setAuthError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    api<AuthMe>("/v1/auth/me")
      .then((result) => {
        if (!cancelled) {
          setMe(result);
          setAuthError(null);
        }
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setMe(null);
          setAuthError(errorMessage(error));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [appliedKey]);

  function applyKey() {
    const value = keyInput.trim();
    if (!value) return;
    setApiKey(value);
    setAppliedKey(value);
  }

  return (
    <div className="flex min-h-screen">
      <aside className="hidden w-60 shrink-0 flex-col border-r border-slate-800 bg-slate-900/50 lg:flex">
        <div className="flex items-center gap-3 border-b border-slate-800 px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-500/15 text-lg font-bold text-emerald-300 ring-1 ring-emerald-500/40">
            G
          </div>
          <div>
            <div className="text-sm font-semibold tracking-wide text-slate-100">
              GhostWire
            </div>
            <div className="text-[11px] uppercase tracking-wider text-slate-500">
              Secure gateway
            </div>
          </div>
        </div>
        <NavLinks />
        <div className="mt-auto px-5 py-4 text-[11px] leading-relaxed text-slate-500">
          All data comes from live API calls. No demo numbers are stored in the
          interface.
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="border-b border-slate-800 bg-slate-950/85 px-4 py-3 backdrop-blur lg:px-8">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="text-sm font-semibold tracking-wide text-slate-200 lg:hidden">
              GhostWire
            </div>
            <div className="hidden text-xs text-slate-500 lg:block">
              Adversarially robust fraud gateway
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {me ? (
                <span
                  className="rounded-full border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] font-semibold uppercase tracking-wide text-slate-300"
                  title={`key ${me.key_prefix}… · ${me.rate_limit_per_min}/min`}
                >
                  {me.role}
                </span>
              ) : (
                <span
                  className="rounded-full border border-rose-500/40 bg-rose-500/10 px-2.5 py-1 text-[11px] font-semibold uppercase tracking-wide text-rose-300"
                  title={authError ?? "not authenticated"}
                >
                  no auth
                </span>
              )}
              <input
                type="password"
                className="input w-48"
                value={keyInput}
                onChange={(event) => setKeyInput(event.target.value)}
                placeholder="X-API-Key"
                aria-label="API key"
              />
              <button className="btn" onClick={applyKey} type="button">
                Apply key
              </button>
            </div>
          </div>
          <div className="mt-3 lg:hidden">
            <NavLinks horizontal />
          </div>
        </header>

        <main className="min-w-0 flex-1 p-4 lg:p-8">
          <div key={appliedKey} className="mx-auto max-w-7xl">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<LiveMonitor />} />
        <Route path="cases" element={<CaseQueue />} />
        <Route path="attack-lab" element={<AttackLab />} />
        <Route path="ledger" element={<Ledger />} />
        <Route path="models" element={<ModelCards />} />
      </Route>
    </Routes>
  );
}
