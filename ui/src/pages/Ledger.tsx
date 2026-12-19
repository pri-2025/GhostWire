import { useCallback, useEffect, useState } from "react";
import { api, errorMessage } from "../api";
import type { LedgerList, TamperResult, VerifyResult } from "../types";
import {
  ErrorBanner,
  Panel,
  Spinner,
  StatCard,
  VerdictBadge,
  shortHash,
  when,
} from "../components/ui";

export default function Ledger() {
  const [blocks, setBlocks] = useState<LedgerList["blocks"]>([]);
  const [total, setTotal] = useState(0);
  const [verify, setVerify] = useState<VerifyResult | null>(null);
  const [tamper, setTamper] = useState<TamperResult | null>(null);
  const [tamperIndex, setTamperIndex] = useState("1");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const data = await api<LedgerList>("/v1/ledger?limit=200");
      setBlocks(data.blocks);
      setTotal(data.total);
      setError(null);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  async function runVerify() {
    try {
      const result = await api<VerifyResult>("/v1/ledger/verify");
      setVerify(result);
      setError(null);
    } catch (err) {
      setError(errorMessage(err));
    }
  }

  async function runTamper() {
    try {
      const parsed = Number(tamperIndex);
      const result = await api<TamperResult>("/v1/ledger/tamper", {
        method: "POST",
        body: { block_index: Number.isFinite(parsed) && parsed > 0 ? parsed : null },
      });
      setTamper(result);
      setError(null);
    } catch (err) {
      setError(errorMessage(err));
    }
  }

  const ordered = [...blocks].reverse();

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Ledger</h1>
        <p className="mt-1 text-sm text-slate-400">
          Every APPROVED decision appends a SHA-256 hash-chained block, signed
          with Ed25519. Each block records the model version and artifact hash.
        </p>
      </div>

      <ErrorBanner message={error} />

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <StatCard label="Blocks stored" value={total} />
        <StatCard
          label="Chain status"
          value={
            verify ? (verify.valid ? "VALID" : "INVALID") : "not checked"
          }
          tone={verify ? (verify.valid ? "good" : "bad") : "default"}
          hint={
            verify
              ? `${verify.blocks_checked}/${verify.blocks_total} blocks checked`
              : undefined
          }
        />
        <div className="panel flex flex-col justify-center gap-2 px-4 py-3.5 sm:col-span-2">
          <div className="flex flex-wrap items-center gap-2">
            <button className="btn btn-primary" onClick={() => void runVerify()}>
              Verify chain
            </button>
            <span className="text-xs text-slate-500">
              Recomputed from stored blocks and the public key
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <label className="flex items-center gap-2 text-xs text-slate-400">
              Block index
              <input
                className="input w-20 py-1"
                value={tamperIndex}
                onChange={(event) => setTamperIndex(event.target.value)}
              />
            </label>
            <button className="btn btn-danger" onClick={() => void runTamper()}>
              Tamper with a block (copy)
            </button>
          </div>
        </div>
      </div>

      {verify && (
        <div
          className={`rounded-xl border px-4 py-3 text-sm ${
            verify.valid
              ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
              : "border-rose-500/40 bg-rose-500/10 text-rose-200"
          }`}
        >
          <div className="font-semibold">
            {verify.valid
              ? "Chain valid — every hash and signature matches."
              : `Chain invalid — first broken block: #${String(
                  verify.first_broken?.index ?? "?",
                )}`}
          </div>
          {!verify.valid && verify.first_broken && (
            <div className="mt-1 text-xs">
              {String(verify.first_broken.reason ?? "")}
              {verify.first_broken.recomputed_hash ? (
                <div className="mono mt-1 break-all">
                  recomputed {String(verify.first_broken.recomputed_hash)}
                </div>
              ) : null}
            </div>
          )}
          {verify.public_key_hex && (
            <div className="mono mt-1 break-all opacity-70">
              ed25519 public key: {verify.public_key_hex}
            </div>
          )}
        </div>
      )}

      {tamper && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-amber-100">
          <div className="font-semibold">
            Tamper demo on a copy — block #{tamper.tampered_index}{" "}
            {tamper.verification.valid ? "unexpectedly verified" : "detected"}
          </div>
          <div className="mt-1 text-xs">{tamper.mutation}</div>
          {tamper.verification.first_broken && (
            <div className="mt-1 text-xs">
              first broken block #{String(tamper.verification.first_broken.index)}:{" "}
              {String(tamper.verification.first_broken.reason ?? "")}
            </div>
          )}
          <div className="mt-1 text-xs opacity-80">{tamper.note}</div>
        </div>
      )}

      <Panel
        title="Blocks"
        actions={loading ? <Spinner /> : undefined}
      >
        <div className="overflow-x-auto">
          <table className="table-base">
            <thead>
              <tr>
                <th>#</th>
                <th>Decision</th>
                <th>Tx hash</th>
                <th>Model</th>
                <th>Model sha256</th>
                <th>Prev hash</th>
                <th>Block hash</th>
                <th>Signature</th>
                <th>Timestamp</th>
              </tr>
            </thead>
            <tbody>
              {ordered.length === 0 && (
                <tr>
                  <td colSpan={9} className="py-8 text-center text-slate-500">
                    No blocks yet. Approved transactions append blocks.
                  </td>
                </tr>
              )}
              {ordered.map((block) => (
                <tr key={block.id}>
                  <td className="font-semibold text-slate-100">{block.index}</td>
                  <td>
                    <VerdictBadge verdict={block.decision} />
                  </td>
                  <td className="mono" title={block.tx_hash}>
                    {shortHash(block.tx_hash)}
                  </td>
                  <td className="text-slate-300">{block.model_version}</td>
                  <td className="mono" title={block.model_sha256}>
                    {shortHash(block.model_sha256)}
                  </td>
                  <td className="mono text-slate-500" title={block.prev_hash}>
                    {shortHash(block.prev_hash)}
                  </td>
                  <td className="mono text-slate-300" title={block.block_hash}>
                    {shortHash(block.block_hash)}
                  </td>
                  <td className="mono text-slate-500" title={block.signature}>
                    {shortHash(block.signature, 12)}
                  </td>
                  <td className="whitespace-nowrap text-xs text-slate-400">
                    {when(block.timestamp)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
