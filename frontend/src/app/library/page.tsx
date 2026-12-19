"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  BookOpen,
  FileAudio,
  FileImage,
  FilePlus2,
  FileText,
  GitBranch,
  LayoutGrid,
  List,
  Search,
  Sparkles,
  User,
} from "lucide-react";
import { api } from "@/lib/api";
import type { MemoryRecord } from "@/lib/types";
import { useShell } from "@/components/shell/AppShell";
import { EmptyState, ErrorBanner, PageHeader, SkeletonGrid, ToneBadge } from "@/components/ui/StateViews";

function SourceIcon({ type }: { type: string }) {
  if (type === "audio") return <FileAudio className="h-3.5 w-3.5 text-[#9B7BFF]" />;
  if (type === "image") return <FileImage className="h-3.5 w-3.5 text-[#F3B969]" />;
  if (type === "pdf") return <FileText className="h-3.5 w-3.5 text-[#55D6E8]" />;
  return <FileText className="h-3.5 w-3.5 text-[#9CA3B8]" />;
}

export default function MemoryLibraryPage() {
  const { openMemoryModal, dataVersion } = useShell();

  const [memories, setMemories] = useState<MemoryRecord[]>([]);
  const [availableTags, setAvailableTags] = useState<string[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [sourceTypes, setSourceTypes] = useState<string[]>([]);

  const [search, setSearch] = useState("");
  const [hybridMode, setHybridMode] = useState(false);
  const [category, setCategory] = useState("All");
  const [sourceType, setSourceType] = useState("All");
  const [tag, setTag] = useState("All");
  const [sortOrder, setSortOrder] = useState<"newest" | "oldest">("newest");
  const [viewMode, setViewMode] = useState<"grid" | "list">("grid");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [scoreMap, setScoreMap] = useState<
    Record<number, { semantic: number | null; rerank: number | null; sources: string[] }>
  >({});

  const loadLibrary = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      if (hybridMode && search.trim()) {
        const [libMeta, hitRes] = await Promise.all([
          api.listMemories({}),
          api.hybridSearch({
            query: search.trim(),
            mode: "hybrid",
            category,
            source_type: sourceType,
            top_k: "15",
            min_semantic_score: "0.15",
          }),
        ]);
        setAvailableTags(libMeta.available_tags);
        setCategories(libMeta.categories);
        setSourceTypes(libMeta.source_types);
        const sMap: Record<
          number,
          { semantic: number | null; rerank: number | null; sources: string[] }
        > = {};
        const mems = hitRes.results.map((r) => {
          sMap[r.memory.id] = {
            semantic: r.semantic_score,
            rerank: r.rerank_score,
            sources: r.retrieval_sources,
          };
          return r.memory;
        });
        setScoreMap(sMap);
        setMemories(mems);
      } else {
        const res = await api.listMemories({
          search: search.trim() || undefined,
          category,
          source_type: sourceType,
          tag,
          sort_order: sortOrder,
        });
        setScoreMap({});
        setMemories(res.memories);
        setAvailableTags(res.available_tags);
        setCategories(res.categories);
        setSourceTypes(res.source_types);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load memories.");
    } finally {
      setLoading(false);
    }
  }, [category, hybridMode, search, sortOrder, sourceType, tag]);

  useEffect(() => {
    const timer = setTimeout(() => {
      loadLibrary();
    }, 180);
    return () => clearTimeout(timer);
  }, [loadLibrary, dataVersion]);

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Personal Archive"
        title="Memory Library"
        subtitle="Search, filter, inspect, edit, or delete your saved notes, recordings, OCR captures, and PDFs."
        rightSlot={
          <>
            <div className="inline-flex rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#101625] p-0.5">
              <button
                type="button"
                onClick={() => setViewMode("grid")}
                aria-label="Grid view"
                className={`rounded-md px-2.5 py-1.5 text-xs ${
                  viewMode === "grid" ? "bg-[#151C2C] text-[#F4F5FA]" : "text-[#9CA3B8]"
                }`}
              >
                <LayoutGrid className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setViewMode("list")}
                aria-label="List view"
                className={`rounded-md px-2.5 py-1.5 text-xs ${
                  viewMode === "list" ? "bg-[#151C2C] text-[#F4F5FA]" : "text-[#9CA3B8]"
                }`}
              >
                <List className="h-3.5 w-3.5" />
              </button>
            </div>
            <Link
              href="/capture"
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#9B7BFF] px-3.5 py-2 text-xs font-semibold text-[#080B12]"
            >
              <FilePlus2 className="h-3.5 w-3.5" />
              Capture
            </Link>
          </>
        }
      />

      {/* Search & Filters */}
      <section className="ns-surface space-y-3 p-4">
        <div className="flex flex-col gap-2 sm:flex-row">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[#9CA3B8]" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search titles, summaries, OCR text, transcripts, people, or tags..."
              className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] py-2 pl-9 pr-3 text-sm text-[#F4F5FA] placeholder-[#9CA3B8]"
            />
          </div>
          <button
            type="button"
            onClick={() => setHybridMode((v) => !v)}
            className={`inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium ${
              hybridMode
                ? "border-[rgba(155,123,255,0.45)] bg-[rgba(155,123,255,0.14)] text-[#C4B5FD]"
                : "border-[rgba(156,163,184,0.2)] bg-[#080B12] text-[#9CA3B8]"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            {hybridMode ? "Semantic + FTS5 Hybrid On" : "Semantic Hybrid"}
          </button>
        </div>

        <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
          <select
            aria-label="Filter by category"
            value={category}
            onChange={(e) => setCategory(e.target.value)}
            className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-xs text-[#F4F5FA]"
          >
            <option value="All">All Categories</option>
            {categories.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by source type"
            value={sourceType}
            onChange={(e) => setSourceType(e.target.value)}
            className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-xs text-[#F4F5FA]"
          >
            <option value="All">All Sources</option>
            {sourceTypes.map((s) => (
              <option key={s} value={s}>
                {s.toUpperCase()}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by tag"
            value={tag}
            disabled={hybridMode}
            onChange={(e) => setTag(e.target.value)}
            className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-xs text-[#F4F5FA] disabled:opacity-50"
          >
            <option value="All">All Tags</option>
            {availableTags.map((t) => (
              <option key={t} value={t}>
                #{t}
              </option>
            ))}
          </select>

          <select
            aria-label="Sort order"
            value={sortOrder}
            disabled={hybridMode}
            onChange={(e) => setSortOrder(e.target.value as "newest" | "oldest")}
            className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-xs text-[#F4F5FA] disabled:opacity-50"
          >
            <option value="newest">Newest first</option>
            <option value="oldest">Oldest first</option>
          </select>
        </div>
      </section>

      {error && <ErrorBanner message={error} onRetry={loadLibrary} />}

      {loading ? (
        <SkeletonGrid count={6} />
      ) : memories.length === 0 ? (
        <EmptyState
          icon={BookOpen}
          title="No saved memories match these filters"
          description="Try clearing your active search query or filters, or capture a new memory."
          action={
            <button
              type="button"
              onClick={() => {
                setSearch("");
                setCategory("All");
                setSourceType("All");
                setTag("All");
                setHybridMode(false);
              }}
              className="rounded-lg border border-[rgba(155,123,255,0.35)] px-4 py-2 text-xs font-medium text-[#9B7BFF]"
            >
              Reset Filters
            </button>
          }
        />
      ) : (
        <>
          <p className="text-xs text-[#9CA3B8]">
            Showing <strong className="text-[#F4F5FA]">{memories.length}</strong> memory item(s)
          </p>

          <div
            className={
              viewMode === "grid"
                ? "grid gap-4 sm:grid-cols-2 lg:grid-cols-3"
                : "space-y-3"
            }
          >
            {memories.map((mem) => {
              const hitInfo = scoreMap[mem.id];
              return (
                <article
                  key={mem.id}
                  onClick={() => openMemoryModal(mem.id)}
                  className="ns-surface group cursor-pointer p-4 transition-colors hover:border-[rgba(243,185,105,0.45)]"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2">
                      <SourceIcon type={mem.source_type} />
                      <h2 className="truncate text-sm font-semibold text-[#F4F5FA] group-hover:text-[#F3B969]">
                        {mem.title}
                      </h2>
                    </div>
                    <ToneBadge tone="amber">{mem.category}</ToneBadge>
                  </div>

                  <p className="mt-1 text-[11px] text-[#9CA3B8]">
                    #{mem.id} • Saved {mem.created_display}
                  </p>

                  <p className="mt-2.5 line-clamp-3 text-xs leading-relaxed text-[#9CA3B8]">
                    {mem.summary || mem.original_content}
                  </p>

                  <div className="mt-3 flex flex-wrap items-center gap-1.5">
                    {mem.person && (
                      <ToneBadge tone="cyan">
                        <User className="h-3 w-3" /> {mem.person}
                      </ToneBadge>
                    )}
                    {(mem.relationship_count ?? 0) > 0 && (
                      <ToneBadge tone="cyan">
                        <GitBranch className="h-3 w-3" /> {mem.relationship_count} linked
                      </ToneBadge>
                    )}
                    {hitInfo?.semantic !== null && hitInfo?.semantic !== undefined && (
                      <ToneBadge tone="violet">
                        {Math.round(hitInfo.semantic * 100)}% match
                      </ToneBadge>
                    )}
                    {mem.tags.slice(0, 3).map((t) => (
                      <ToneBadge key={t} tone="neutral">
                        #{t}
                      </ToneBadge>
                    ))}
                  </div>
                </article>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
