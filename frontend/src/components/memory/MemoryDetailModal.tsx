"use client";

import React, { useEffect, useState } from "react";
import {
  Calendar,
  Edit3,
  GitBranch,
  Link2,
  Loader2,
  Trash2,
  User,
  X,
} from "lucide-react";
import { api } from "@/lib/api";
import type { MemoryRecord, RelationshipRecord, TimelineEventRecord } from "@/lib/types";
import { ErrorBanner, ToneBadge } from "@/components/ui/StateViews";
import { useToast } from "@/components/ui/ToastProvider";

const DEFAULT_CATEGORIES = [
  "Education",
  "Career",
  "Friends",
  "Family",
  "Shopping",
  "Health and Fitness",
  "Finance",
  "Travel",
  "Ideas",
  "Daily Tasks",
  "Important Information",
];

interface DetailPayload {
  memory: MemoryRecord;
  related: Array<{
    relationship: RelationshipRecord;
    related_memory: MemoryRecord;
    relationship_type: string;
    explanation: string;
    confidence: number;
    direction: string;
  }>;
  timeline_events: TimelineEventRecord[];
  merge_history: Array<{
    id: number;
    target_memory_id: number;
    merged_title: string;
    added_content: string;
    added_source_type: string;
    merged_summary: string;
    merged_at: string;
  }>;
}

export function MemoryDetailModal({
  memoryId,
  onClose,
  onSelectMemory,
  onChanged,
}: {
  memoryId: number | null;
  onClose: () => void;
  onSelectMemory: (id: number) => void;
  onChanged?: () => void;
}) {
  const { pushToast } = useToast();
  const [detail, setDetail] = useState<DetailPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [saving, setSaving] = useState(false);

  const [editTitle, setEditTitle] = useState("");
  const [editContent, setEditContent] = useState("");
  const [editExtracted, setEditExtracted] = useState("");
  const [editCategory, setEditCategory] = useState("Important Information");
  const [editPerson, setEditPerson] = useState("");
  const [editTags, setEditTags] = useState("");
  const [editSummary, setEditSummary] = useState("");

  useEffect(() => {
    if (memoryId === null) {
      setDetail(null);
      setEditing(false);
      setConfirmDelete(false);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    setEditing(false);
    setConfirmDelete(false);

    api
      .getMemoryDetail(memoryId)
      .then((res) => {
        if (cancelled) return;
        setDetail(res);
        const m = res.memory;
        setEditTitle(m.title);
        setEditContent(m.original_content);
        setEditExtracted(m.extracted_text);
        setEditCategory(m.category);
        setEditPerson(m.person);
        setEditTags(m.tags.join(", "));
        setEditSummary(m.summary);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Failed to load memory.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [memoryId]);

  useEffect(() => {
    if (memoryId === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [memoryId, onClose]);

  if (memoryId === null) return null;

  const handleSaveEdit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!detail) return;
    setSaving(true);
    try {
      await api.updateMemory(detail.memory.id, {
        title: editTitle,
        original_content: editContent,
        extracted_text: detail.memory.source_type === "text" ? editContent : editExtracted,
        category: editCategory,
        person: editPerson,
        tags: editTags,
        summary: editSummary,
      });
      const refreshed = await api.getMemoryDetail(detail.memory.id);
      setDetail(refreshed);
      setEditing(false);
      pushToast(`Updated memory #${detail.memory.id}`, "success");
      onChanged?.();
    } catch (err) {
      pushToast("Could not update memory", "error", err instanceof Error ? err.message : undefined);
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async () => {
    if (!detail) return;
    setSaving(true);
    try {
      await api.deleteMemory(detail.memory.id);
      pushToast(`Deleted memory #${detail.memory.id}`, "info");
      onChanged?.();
      onClose();
    } catch (err) {
      pushToast("Delete failed", "error", err instanceof Error ? err.message : undefined);
    } finally {
      setSaving(false);
    }
  };

  const mem = detail?.memory;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Memory details"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="max-h-[88vh] w-full max-w-3xl overflow-y-auto rounded-[12px] border border-[rgba(156,163,184,0.22)] bg-[#101625] p-6 shadow-2xl">
        <div className="flex items-start justify-between gap-4 border-b border-[rgba(156,163,184,0.14)] pb-4">
          <div className="min-w-0">
            <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#F3B969]">
              Memory Node #{memoryId}
            </p>
            <h2 className="mt-1 truncate text-xl font-semibold text-[#F4F5FA]">
              {mem ? mem.title : "Loading memory..."}
            </h2>
            {mem && (
              <p className="mt-1 text-xs text-[#9CA3B8]">
                {mem.category} • {mem.source_type.toUpperCase()} • Saved {mem.created_display}
              </p>
            )}
          </div>
          <div className="flex items-center gap-1.5">
            {mem && !editing && (
              <>
                <button
                  type="button"
                  onClick={() => setEditing(true)}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[rgba(156,163,184,0.2)] bg-[#151C2C] px-2.5 py-1.5 text-xs font-medium text-[#F4F5FA] hover:border-[#9B7BFF]"
                >
                  <Edit3 className="h-3.5 w-3.5" />
                  Edit
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmDelete((v) => !v)}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[rgba(243,185,105,0.28)] bg-[rgba(243,185,105,0.08)] px-2.5 py-1.5 text-xs font-medium text-[#F3B969] hover:bg-[rgba(243,185,105,0.15)]"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Delete
                </button>
              </>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close memory dialog"
              className="rounded-md p-1.5 text-[#9CA3B8] hover:bg-[#151C2C] hover:text-[#F4F5FA]"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {loading && (
          <div className="flex items-center justify-center py-12 text-sm text-[#9CA3B8]">
            <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#9B7BFF]" />
            Loading memory record...
          </div>
        )}

        {error && (
          <div className="mt-4">
            <ErrorBanner message={error} />
          </div>
        )}

        {confirmDelete && mem && (
          <div className="mt-4 rounded-lg border border-[rgba(243,185,105,0.4)] bg-[rgba(243,185,105,0.08)] p-4">
            <p className="text-sm text-[#F4F5FA]">
              Permanently delete <strong>{mem.title}</strong>? This removes its SQLite record,
              ChromaDB vectors, timeline links, and relationships.
            </p>
            <div className="mt-3 flex gap-2">
              <button
                type="button"
                disabled={saving}
                onClick={handleDelete}
                className="rounded-md bg-[#F3B969] px-3 py-1.5 text-xs font-semibold text-[#080B12] hover:opacity-90 disabled:opacity-50"
              >
                {saving ? "Deleting..." : "Confirm Delete"}
              </button>
              <button
                type="button"
                onClick={() => setConfirmDelete(false)}
                className="rounded-md border border-[rgba(156,163,184,0.2)] px-3 py-1.5 text-xs text-[#9CA3B8] hover:text-[#F4F5FA]"
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        {mem && editing && (
          <form onSubmit={handleSaveEdit} className="mt-4 space-y-4">
            <div>
              <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">Title</label>
              <input
                value={editTitle}
                onChange={(e) => setEditTitle(e.target.value)}
                required
                className="w-full rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
              />
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">Category</label>
                <select
                  value={editCategory}
                  onChange={(e) => setEditCategory(e.target.value)}
                  className="w-full rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
                >
                  {DEFAULT_CATEGORIES.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">
                  Associated People
                </label>
                <input
                  value={editPerson}
                  onChange={(e) => setEditPerson(e.target.value)}
                  className="w-full rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
                />
              </div>
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">Tags</label>
              <input
                value={editTags}
                onChange={(e) => setEditTags(e.target.value)}
                className="w-full rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">Summary</label>
              <input
                value={editSummary}
                onChange={(e) => setEditSummary(e.target.value)}
                className="w-full rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">
                {mem.source_type === "text" ? "Content" : "Extracted Text / Transcript"}
              </label>
              <textarea
                rows={5}
                value={mem.source_type === "text" ? editContent : editExtracted}
                onChange={(e) =>
                  mem.source_type === "text"
                    ? setEditContent(e.target.value)
                    : setEditExtracted(e.target.value)
                }
                required
                className="w-full rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
              />
            </div>
            <div className="flex gap-2 pt-2">
              <button
                type="submit"
                disabled={saving}
                className="rounded-md bg-[#9B7BFF] px-4 py-2 text-xs font-semibold text-[#080B12] hover:opacity-90 disabled:opacity-50"
              >
                {saving ? "Saving..." : "Save Changes"}
              </button>
              <button
                type="button"
                onClick={() => setEditing(false)}
                className="rounded-md border border-[rgba(156,163,184,0.2)] px-4 py-2 text-xs text-[#9CA3B8] hover:text-[#F4F5FA]"
              >
                Cancel
              </button>
            </div>
          </form>
        )}

        {mem && !editing && detail && (
          <div className="mt-5 space-y-5 text-sm">
            {mem.summary && (
              <div className="rounded-lg border border-[rgba(155,123,255,0.24)] bg-[rgba(155,123,255,0.06)] p-3.5">
                <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#9B7BFF]">
                  AI Summary
                </p>
                <p className="mt-1 leading-relaxed text-[#F4F5FA]">{mem.summary}</p>
              </div>
            )}

            <div className="flex flex-wrap gap-1.5">
              {mem.person && (
                <ToneBadge tone="cyan">
                  <User className="h-3 w-3" /> {mem.person}
                </ToneBadge>
              )}
              {mem.tags.map((t) => (
                <ToneBadge key={t} tone="neutral">
                  #{t}
                </ToneBadge>
              ))}
            </div>

            {Object.keys(mem.entities).length > 0 && (
              <div className="ns-elevated p-3.5">
                <p className="mb-2 text-xs font-semibold uppercase tracking-[0.12em] text-[#9CA3B8]">
                  Extracted Entities
                </p>
                <div className="grid gap-2 sm:grid-cols-2">
                  {Object.entries(mem.entities).map(([etype, vals]) => (
                    <div key={etype} className="text-xs">
                      <span className="font-medium capitalize text-[#55D6E8]">{etype}: </span>
                      <span className="text-[#F4F5FA]">{vals.join(", ")}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {mem.source_type !== "text" && mem.extracted_text && (
              <div>
                <p className="mb-1.5 text-xs font-semibold uppercase tracking-[0.12em] text-[#9CA3B8]">
                  Extracted Text / Transcript
                </p>
                <div className="max-h-48 overflow-y-auto whitespace-pre-wrap rounded-lg border border-[rgba(156,163,184,0.14)] bg-[#080B12] p-3.5 text-xs leading-relaxed text-[#F4F5FA]">
                  {mem.extracted_text}
                </div>
              </div>
            )}

            <div>
              <p className="mb-1.5 text-xs font-semibold uppercase tracking-[0.12em] text-[#9CA3B8]">
                Original Memory Content
              </p>
              <div className="whitespace-pre-wrap rounded-lg border border-[rgba(156,163,184,0.14)] bg-[#080B12] p-3.5 text-sm leading-relaxed text-[#F4F5FA]">
                {mem.original_content}
              </div>
            </div>

            {detail.timeline_events.length > 0 && (
              <div>
                <p className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-[0.12em] text-[#9CA3B8]">
                  <Calendar className="h-3.5 w-3.5 text-[#9B7BFF]" /> Timeline Events
                </p>
                <div className="space-y-2">
                  {detail.timeline_events.map((ev) => (
                    <div key={ev.id} className="ns-elevated p-3 text-xs">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-medium text-[#F4F5FA]">{ev.event_title}</span>
                        <ToneBadge tone="violet">{ev.event_date_display}</ToneBadge>
                      </div>
                      {ev.event_description && (
                        <p className="mt-1 text-[#9CA3B8]">{ev.event_description}</p>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {detail.related.length > 0 && (
              <div>
                <p className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-[0.12em] text-[#9CA3B8]">
                  <Link2 className="h-3.5 w-3.5 text-[#55D6E8]" /> Related Memories (
                  {detail.related.length})
                </p>
                <div className="space-y-2">
                  {detail.related.map((rel) => (
                    <div
                      key={rel.relationship.id}
                      className="ns-elevated flex items-center justify-between gap-3 p-3"
                    >
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="truncate font-medium text-[#F4F5FA]">
                            {rel.related_memory.title}
                          </span>
                          <ToneBadge tone="cyan">
                            {rel.relationship_type} ({Math.round(rel.confidence * 100)}%)
                          </ToneBadge>
                        </div>
                        <p className="mt-0.5 text-xs text-[#9CA3B8]">{rel.explanation}</p>
                      </div>
                      <button
                        type="button"
                        onClick={() => onSelectMemory(rel.related_memory.id)}
                        className="shrink-0 rounded-md border border-[rgba(85,214,232,0.3)] px-2.5 py-1 text-xs font-medium text-[#55D6E8] hover:bg-[rgba(85,214,232,0.10)]"
                      >
                        Open
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {detail.merge_history.length > 0 && (
              <div>
                <p className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-[0.12em] text-[#9CA3B8]">
                  <GitBranch className="h-3.5 w-3.5 text-[#F3B969]" /> Merge History (
                  {detail.merge_history.length})
                </p>
                <div className="space-y-2">
                  {detail.merge_history.map((mh) => (
                    <div key={mh.id} className="ns-elevated p-3 text-xs">
                      <p className="text-[#9CA3B8]">
                        Merged from <strong className="text-[#F4F5FA]">{mh.merged_title}</strong> (
                        {mh.added_source_type})
                      </p>
                      <p className="mt-1 text-[#F4F5FA]">{mh.added_content}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
