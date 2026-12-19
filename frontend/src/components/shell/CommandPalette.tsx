"use client";

import React, { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  Activity,
  BookOpen,
  Clock,
  Compass,
  FilePlus2,
  MessageSquare,
  Search,
  Settings,
  Share2,
  X,
} from "lucide-react";
import { api } from "@/lib/api";
import type { MemoryRecord } from "@/lib/types";

const NAV_ACTIONS = [
  { label: "Neural Dashboard", href: "/", icon: Compass, keywords: "home overview neural" },
  { label: "Ask RecallMe", href: "/ask", icon: MessageSquare, keywords: "chat voice rag ai" },
  { label: "Memory Library", href: "/library", icon: BookOpen, keywords: "all memories search" },
  { label: "Capture Memory", href: "/capture", icon: FilePlus2, keywords: "add text audio image ocr pdf" },
  { label: "Neural Graph", href: "/graph", icon: Share2, keywords: "knowledge graph nodes connections" },
  { label: "Timeline", href: "/timeline", icon: Clock, keywords: "history events dates" },
  { label: "Personal Insights", href: "/insights", icon: Activity, keywords: "analytics trends" },
  { label: "Settings", href: "/settings", icon: Settings, keywords: "gemini index system" },
];

export function CommandPalette({
  open,
  onClose,
  onOpenMemory,
}: {
  open: boolean;
  onClose: () => void;
  onOpenMemory: (id: number) => void;
}) {
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [memories, setMemories] = useState<MemoryRecord[]>([]);

  useEffect(() => {
    if (!open) {
      setQuery("");
      return;
    }
    let cancelled = false;
    api
      .listMemories({ search: query.trim() || undefined, limit: "6" })
      .then((res) => {
        if (!cancelled) setMemories(res.memories);
      })
      .catch(() => {
        if (!cancelled) setMemories([]);
      });
    return () => {
      cancelled = true;
    };
  }, [open, query]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const q = query.trim().toLowerCase();
  const matchedPages = NAV_ACTIONS.filter(
    (item) =>
      !q || item.label.toLowerCase().includes(q) || item.keywords.includes(q)
  );

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Global command palette"
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/75 px-4 pt-20"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-xl overflow-hidden rounded-[12px] border border-[rgba(155,123,255,0.3)] bg-[#101625] shadow-2xl">
        <div className="flex items-center gap-2.5 border-b border-[rgba(156,163,184,0.14)] px-4 py-3">
          <Search className="h-4 w-4 text-[#9B7BFF]" />
          <input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to a Neural Space view or search saved memories..."
            className="w-full bg-transparent text-sm text-[#F4F5FA] placeholder-[#9CA3B8] focus:outline-none"
          />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close search"
            className="rounded p-1 text-[#9CA3B8] hover:text-[#F4F5FA]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="max-h-96 overflow-y-auto p-3 space-y-4">
          {matchedPages.length > 0 && (
            <div>
              <p className="mb-1.5 px-2 text-[11px] font-semibold uppercase tracking-[0.12em] text-[#9CA3B8]">
                Navigation
              </p>
              <div className="space-y-1">
                {matchedPages.map((item) => {
                  const Icon = item.icon;
                  return (
                    <button
                      key={item.href}
                      type="button"
                      onClick={() => {
                        router.push(item.href);
                        onClose();
                      }}
                      className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-sm text-[#F4F5FA] hover:bg-[#151C2C]"
                    >
                      <Icon className="h-4 w-4 text-[#9B7BFF]" />
                      <span>{item.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          <div>
            <p className="mb-1.5 px-2 text-[11px] font-semibold uppercase tracking-[0.12em] text-[#9CA3B8]">
              Saved Memories
            </p>
            {memories.length === 0 ? (
              <p className="px-2 py-2 text-xs text-[#9CA3B8]">No matching saved memories.</p>
            ) : (
              <div className="space-y-1">
                {memories.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => {
                      onClose();
                      onOpenMemory(m.id);
                    }}
                    className="flex w-full items-center justify-between gap-3 rounded-lg px-2.5 py-2 text-left hover:bg-[#151C2C]"
                  >
                    <div className="min-w-0">
                      <p className="truncate text-sm font-medium text-[#F4F5FA]">{m.title}</p>
                      <p className="truncate text-xs text-[#9CA3B8]">
                        {m.category} • {m.created_display}
                      </p>
                    </div>
                    <span className="shrink-0 text-[11px] text-[#F3B969]">#{m.id}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
