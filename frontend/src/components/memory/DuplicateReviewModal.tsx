"use client";

import React from "react";
import { AlertTriangle, GitMerge, Save, Trash2, X } from "lucide-react";
import type { DuplicateCheckResponse } from "@/lib/types";
import { ToneBadge } from "@/components/ui/StateViews";

export function DuplicateReviewModal({
  duplicate,
  draftTitle,
  busy,
  onMerge,
  onSaveAnyway,
  onDiscard,
}: {
  duplicate: DuplicateCheckResponse | null;
  draftTitle: string;
  busy: boolean;
  onMerge: (targetMemoryId: number) => void;
  onSaveAnyway: () => void;
  onDiscard: () => void;
}) {
  if (!duplicate || !duplicate.has_duplicates) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Duplicate memory review"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
    >
      <div className="max-h-[85vh] w-full max-w-2xl overflow-y-auto rounded-[12px] border border-[rgba(243,185,105,0.35)] bg-[#101625] p-6 shadow-2xl">
        <div className="flex items-start justify-between gap-4 border-b border-[rgba(156,163,184,0.14)] pb-4">
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#F3B969]" />
            <div>
              <h2 className="text-lg font-semibold text-[#F4F5FA]">
                Similar Memory Detected ({duplicate.level.toUpperCase()} match)
              </h2>
              <p className="mt-0.5 text-xs text-[#9CA3B8]">
                Review matches before saving <strong>{draftTitle || "this note"}</strong>. Existing
                memories are never overwritten automatically.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onDiscard}
            aria-label="Discard duplicate draft"
            className="rounded p-1 text-[#9CA3B8] hover:text-[#F4F5FA]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-4 space-y-3">
          {duplicate.candidates.slice(0, 3).map((cand) => (
            <div key={cand.memory.id} className="ns-elevated p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <p className="font-medium text-[#F4F5FA]">
                    #{cand.memory.id} — {cand.memory.title}
                  </p>
                  <p className="text-xs text-[#9CA3B8]">
                    {cand.memory.category} • Saved {cand.memory.created_display}
                  </p>
                </div>
                <div className="flex items-center gap-1.5">
                  <ToneBadge tone={cand.level === "high" ? "amber" : "cyan"}>
                    {cand.reason}
                  </ToneBadge>
                  {cand.semantic_score !== null && (
                    <ToneBadge tone="neutral">
                      {Math.round(cand.semantic_score * 100)}% match
                    </ToneBadge>
                  )}
                </div>
              </div>
              <p className="mt-2 line-clamp-3 text-xs leading-relaxed text-[#9CA3B8]">
                {cand.memory.summary || cand.memory.original_content}
              </p>
              <div className="mt-3">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onMerge(cand.memory.id)}
                  className="inline-flex items-center gap-1.5 rounded-md bg-[#55D6E8] px-3 py-1.5 text-xs font-semibold text-[#080B12] hover:opacity-90 disabled:opacity-50"
                >
                  <GitMerge className="h-3.5 w-3.5" />
                  Merge Into #{cand.memory.id}
                </button>
              </div>
            </div>
          ))}
        </div>

        <div className="mt-5 flex flex-wrap justify-end gap-2 border-t border-[rgba(156,163,184,0.14)] pt-4">
          <button
            type="button"
            disabled={busy}
            onClick={onDiscard}
            className="inline-flex items-center gap-1.5 rounded-md border border-[rgba(156,163,184,0.22)] px-3.5 py-2 text-xs font-medium text-[#9CA3B8] hover:text-[#F4F5FA] disabled:opacity-50"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Discard Draft
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={onSaveAnyway}
            className="inline-flex items-center gap-1.5 rounded-md bg-[#9B7BFF] px-4 py-2 text-xs font-semibold text-[#080B12] hover:opacity-90 disabled:opacity-50"
          >
            <Save className="h-3.5 w-3.5" />
            Save Anyway as New Memory
          </button>
        </div>
      </div>
    </div>
  );
}
