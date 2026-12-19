"use client";

import React, { useEffect, useState } from "react";
import { Database, Lock, RefreshCw, Sparkles, Wifi } from "lucide-react";
import { api } from "@/lib/api";
import { useShell } from "@/components/shell/AppShell";
import { ErrorBanner, PageHeader, SkeletonGrid, ToneBadge } from "@/components/ui/StateViews";
import { useToast } from "@/components/ui/ToastProvider";

type SettingsPayload = Awaited<ReturnType<typeof api.getSettings>>;

export default function SettingsPage() {
  const { bumpDataVersion } = useShell();
  const { pushToast } = useToast();

  const [data, setData] = useState<SettingsPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  const load = () => {
    setLoading(true);
    setError(null);
    api
      .getSettings()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load settings."))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, []);

  const handleTestGemini = async () => {
    setBusyAction("gemini");
    try {
      const res = await api.testGemini();
      pushToast(res.ok ? "Gemini connected" : "Gemini check failed", res.ok ? "success" : "error", res.message);
    } catch (err) {
      pushToast("Gemini connection check failed", "error", err instanceof Error ? err.message : undefined);
    } finally {
      setBusyAction(null);
    }
  };

  const handleRebuildIndex = async () => {
    setBusyAction("rebuild");
    try {
      const res = await api.rebuildIndex();
      pushToast(`Rebuilt vector index (${res.chunks_indexed} chunks)`, "success");
      load();
    } catch (err) {
      pushToast("Rebuild failed", "error", err instanceof Error ? err.message : undefined);
    } finally {
      setBusyAction(null);
    }
  };

  const handleBackfill = async () => {
    setBusyAction("backfill");
    try {
      const res = await api.backfillSmart();
      pushToast(
        `Smart enrichment complete`,
        "success",
        `${res.updated} updated, ${res.skipped} skipped, ${res.errors} failed.`
      );
      bumpDataVersion();
      load();
    } catch (err) {
      pushToast("Enrichment failed", "error", err instanceof Error ? err.message : undefined);
    } finally {
      setBusyAction(null);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="System & Privacy"
        title="Settings"
        subtitle="Local-first configuration, Gemini connectivity check, and ChromaDB index maintenance. API keys never leave your Mac."
      />

      {error && <ErrorBanner message={error} onRetry={load} />}
      {loading && <SkeletonGrid count={2} />}

      {data && (
        <div className="grid gap-4 lg:grid-cols-2">
          <section className="ns-surface space-y-4 p-5">
            <div className="flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-[#F4F5FA]">
                <Wifi className="h-4 w-4 text-[#9B7BFF]" /> Gemini Provider Status
              </h2>
              <ToneBadge tone={data.gemini_configured ? "cyan" : "amber"}>
                {data.gemini_configured ? "Key Configured (Hidden)" : "Key Missing"}
              </ToneBadge>
            </div>
            <div className="space-y-2 text-xs text-[#9CA3B8]">
              <p>
                Provider: <strong className="text-[#F4F5FA]">{data.provider}</strong>
              </p>
              <p>
                Active Model: <strong className="text-[#F4F5FA]">{data.active_model}</strong>
              </p>
              <p>
                <code>.env</code> Detected:{" "}
                <strong className="text-[#F4F5FA]">{data.env_detected ? "Yes" : "No"}</strong>
              </p>
              <p>
                Local Voice / TTS:{" "}
                <strong className="text-[#F4F5FA]">
                  {data.voice_enabled ? "Voice Enabled" : "Disabled"} •{" "}
                  {data.tts_available ? "Offline TTS Ready" : "TTS Unavailable"}
                </strong>
              </p>
            </div>
            <button
              type="button"
              disabled={busyAction !== null}
              onClick={handleTestGemini}
              className="rounded-lg bg-[#9B7BFF] px-4 py-2 text-xs font-semibold text-[#080B12] disabled:opacity-50"
            >
              {busyAction === "gemini" ? "Testing connection..." : "Test Gemini Connection"}
            </button>
          </section>

          <section className="ns-surface space-y-4 p-5">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#F4F5FA]">
              <Database className="h-4 w-4 text-[#55D6E8]" /> Vector Store & Enrichment
            </h2>
            <div className="space-y-2 text-xs text-[#9CA3B8]">
              <p>
                Embedding Model:{" "}
                <strong className="text-[#F4F5FA]">{data.vector_stats.embedding_model}</strong>
              </p>
              <p>
                Indexed Memories:{" "}
                <strong className="text-[#F4F5FA]">
                  {data.vector_stats.indexed_memories} / {data.memory_stats.total_memories} (
                  {data.vector_stats.chunk_count} vector chunks)
                </strong>
              </p>
              <p className="truncate">
                SQLite Database: <strong className="text-[#F4F5FA]">{data.sqlite_path}</strong>
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={handleRebuildIndex}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[rgba(85,214,232,0.34)] bg-[rgba(85,214,232,0.08)] px-3.5 py-2 text-xs font-medium text-[#55D6E8] disabled:opacity-50"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                {busyAction === "rebuild" ? "Rebuilding..." : "Rebuild Vector Index"}
              </button>
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={handleBackfill}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[rgba(155,123,255,0.34)] bg-[rgba(155,123,255,0.08)] px-3.5 py-2 text-xs font-medium text-[#C4B5FD] disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {busyAction === "backfill" ? "Enriching..." : "Enrich Existing Memories"}
              </button>
            </div>
          </section>

          <section className="ns-surface lg:col-span-2 p-5">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-[#F4F5FA]">
              <Lock className="h-4 w-4 text-[#F3B969]" /> Local-First Data Protection
            </h2>
            <p className="mt-2 text-xs leading-relaxed text-[#9CA3B8]">
              SQLite, FTS5 full-text indexes, ChromaDB vectors, uploaded audio/images/PDFs, Whisper
              transcription, Tesseract OCR, and offline TTS stay on your local machine. Only bounded
              retrieved excerpts matching your question are sent to Gemini when you ask a query.
              Max upload size: {data.max_upload_size_mb} MB.
            </p>
          </section>
        </div>
      )}
    </div>
  );
}
