"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import {
  ArrowRight,
  Brain,
  Calendar,
  FilePlus2,
  GitBranch,
  MessageSquare,
  Sparkles,
  Users,
} from "lucide-react";
import { api } from "@/lib/api";
import type { DashboardPayload, KnowledgeGraphNode } from "@/lib/types";
import { NeuralGraphCanvas } from "@/components/neural/NeuralGraphCanvas";
import { useShell } from "@/components/shell/AppShell";
import { EmptyState, ErrorBanner, SkeletonGrid, ToneBadge } from "@/components/ui/StateViews";

export default function NeuralDashboardPage() {
  const { openMemoryModal, dataVersion } = useShell();
  const [data, setData] = useState<DashboardPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedNodeKey, setSelectedNodeKey] = useState<string | null>(null);

  const load = () => {
    setLoading(true);
    setError(null);
    api
      .getDashboard()
      .then((res) => {
        setData(res);
        if (res.graph_preview.nodes.length > 0 && !selectedNodeKey) {
          setSelectedNodeKey(res.graph_preview.nodes[0].node_key);
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load dashboard."))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dataVersion]);

  const selectedNode: KnowledgeGraphNode | undefined = data?.graph_preview.nodes.find(
    (n) => n.node_key === selectedNodeKey
  );

  const maxActivity = Math.max(1, ...(data?.activity.map((a) => a.count) || [1]));

  return (
    <div className="space-y-6">
      {/* Neural Space Hero */}
      <section className="ns-ambient-hero p-5 sm:p-7">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-[#9B7BFF]">
              RecallMe AI • Neural Space
            </p>
            <h1 className="mt-1.5 text-2xl font-semibold tracking-tight text-[#F4F5FA] sm:text-3xl">
              Welcome to your Neural Space
            </h1>
            <p className="mt-1.5 max-w-2xl text-sm leading-relaxed text-[#9CA3B8]">
              Your memories, ideas and experiences are connected here.
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            <Link
              href="/ask"
              className="inline-flex items-center gap-2 rounded-lg bg-[#9B7BFF] px-4 py-2 text-xs font-semibold text-[#080B12] hover:opacity-90"
            >
              <MessageSquare className="h-3.5 w-3.5" />
              Ask RecallMe
            </Link>
            <Link
              href="/capture"
              className="inline-flex items-center gap-2 rounded-lg border border-[rgba(85,214,232,0.34)] bg-[rgba(85,214,232,0.08)] px-4 py-2 text-xs font-semibold text-[#55D6E8] hover:bg-[rgba(85,214,232,0.14)]"
            >
              <FilePlus2 className="h-3.5 w-3.5" />
              Capture Memory
            </Link>
          </div>
        </div>

        {/* Interactive Neural Preview */}
        <div className="mt-6">
          {loading ? (
            <div className="h-[320px] animate-pulse rounded-[10px] bg-[#080B12]" />
          ) : error ? (
            <ErrorBanner message={error} onRetry={load} />
          ) : data && data.graph_preview.nodes.length > 0 ? (
            <div className="grid gap-4 lg:grid-cols-[1.65fr_1fr]">
              <NeuralGraphCanvas
                nodes={data.graph_preview.nodes}
                edges={data.graph_preview.edges}
                selectedNodeKey={selectedNodeKey}
                onSelectNode={setSelectedNodeKey}
                heightClass="h-[320px]"
                compact
              />
              <div className="ns-elevated flex flex-col justify-between p-4">
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#55D6E8]">
                      Active Node
                    </span>
                    <Link
                      href="/graph"
                      className="inline-flex items-center gap-1 text-xs font-medium text-[#9B7BFF] hover:underline"
                    >
                      Full Graph <ArrowRight className="h-3 w-3" />
                    </Link>
                  </div>
                  {selectedNode ? (
                    <div className="mt-3 space-y-2.5">
                      <ToneBadge tone={selectedNode.node_type === "memory" ? "amber" : "cyan"}>
                        {selectedNode.node_type.replace("_", " ")}
                      </ToneBadge>
                      <h2 className="text-base font-semibold text-[#F4F5FA]">
                        {selectedNode.label}
                      </h2>
                      <p className="text-xs leading-relaxed text-[#9CA3B8]">
                        {typeof selectedNode.metadata?.summary === "string" &&
                        selectedNode.metadata.summary
                          ? selectedNode.metadata.summary
                          : `Referenced across ${selectedNode.source_memory_ids.length} saved memory record(s).`}
                      </p>
                    </div>
                  ) : (
                    <p className="mt-3 text-xs text-[#9CA3B8]">
                      Select any node in your neural network to inspect its source memory.
                    </p>
                  )}
                </div>

                {selectedNode && selectedNode.source_memory_ids.length > 0 && (
                  <div className="mt-4 space-y-1.5 border-t border-[rgba(156,163,184,0.14)] pt-3">
                    <p className="text-[11px] font-medium text-[#9CA3B8]">Source Memories</p>
                    {selectedNode.source_memory_ids.slice(0, 3).map((mid) => (
                      <button
                        key={mid}
                        type="button"
                        onClick={() => openMemoryModal(mid)}
                        className="flex w-full items-center justify-between rounded-md border border-[rgba(243,185,105,0.28)] bg-[rgba(243,185,105,0.08)] px-3 py-1.5 text-xs font-medium text-[#F3B969] hover:bg-[rgba(243,185,105,0.16)]"
                      >
                        <span>Inspect Memory #{mid}</span>
                        <ArrowRight className="h-3.5 w-3.5" />
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ) : (
            <EmptyState
              icon={Brain}
              title="Your neural space is waiting for your first memory"
              description="Capture a text note, voice memo, screenshot, or PDF document to illuminate your personal memory graph."
              action={
                <Link
                  href="/capture"
                  className="inline-flex items-center gap-2 rounded-lg bg-[#9B7BFF] px-4 py-2 text-xs font-semibold text-[#080B12]"
                >
                  <FilePlus2 className="h-3.5 w-3.5" />
                  Capture Your First Memory
                </Link>
              }
            />
          )}
        </div>
      </section>

      {loading && <SkeletonGrid count={4} />}

      {data && (
        <>
          {/* Real KPI Strip */}
          <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="ns-surface p-4">
              <div className="flex items-center justify-between text-xs text-[#9CA3B8]">
                <span>Total Memories</span>
                <Brain className="h-4 w-4 text-[#F3B969]" />
              </div>
              <p className="mt-2 text-2xl font-semibold text-[#F4F5FA]">
                {data.stats.total_memories}
              </p>
              <p className="mt-1 text-[11px] text-[#9CA3B8]">
                {data.stats.saved_today} added today
              </p>
            </div>

            <div className="ns-surface p-4">
              <div className="flex items-center justify-between text-xs text-[#9CA3B8]">
                <span>Knowledge Connections</span>
                <GitBranch className="h-4 w-4 text-[#55D6E8]" />
              </div>
              <p className="mt-2 text-2xl font-semibold text-[#F4F5FA]">
                {data.graph_preview.stats.total_edges}
              </p>
              <p className="mt-1 text-[11px] text-[#9CA3B8]">
                {data.insights.total_relationships} memory link(s) •{" "}
                {data.graph_preview.stats.total_nodes} graph node(s)
              </p>
            </div>

            <div className="ns-surface p-4">
              <div className="flex items-center justify-between text-xs text-[#9CA3B8]">
                <span>People Remembered</span>
                <Users className="h-4 w-4 text-[#55D6E8]" />
              </div>
              <p className="mt-2 text-2xl font-semibold text-[#F4F5FA]">
                {data.insights.top_people.length}
              </p>
              <p className="mt-1 truncate text-[11px] text-[#9CA3B8]">
                {data.insights.top_people.length > 0
                  ? data.insights.top_people
                      .slice(0, 3)
                      .map((p) => p.name)
                      .join(", ")
                  : "No people recorded yet"}
              </p>
            </div>

            <div className="ns-surface p-4">
              <div className="flex items-center justify-between text-xs text-[#9CA3B8]">
                <span>Timeline Events</span>
                <Calendar className="h-4 w-4 text-[#9B7BFF]" />
              </div>
              <p className="mt-2 text-2xl font-semibold text-[#F4F5FA]">
                {data.insights.timeline_stats.total_events}
              </p>
              <p className="mt-1 text-[11px] text-[#9CA3B8]">
                {data.insights.timeline_stats.dated_events} with explicit dates
              </p>
            </div>
          </section>

          {/* Activity + Knowledge Areas */}
          <section className="grid gap-4 lg:grid-cols-2">
            <div className="ns-surface p-5">
              <div className="mb-4 flex items-center justify-between">
                <h2 className="text-sm font-semibold text-[#F4F5FA]">Recent Activity (14 Days)</h2>
                <span className="text-[11px] text-[#9CA3B8]">Real SQLite save dates</span>
              </div>
              <div className="flex h-28 items-end gap-1.5">
                {data.activity.map((pt) => {
                  const pct = pt.count > 0 ? Math.max(14, Math.round((pt.count / maxActivity) * 100)) : 4;
                  return (
                    <div
                      key={pt.date}
                      title={`${pt.date}: ${pt.count} saved`}
                      className="flex flex-1 flex-col items-center justify-end gap-1"
                    >
                      <div
                        className="w-full rounded-t-sm transition-all"
                        style={{
                          height: `${pct}%`,
                          backgroundColor: pt.count > 0 ? "#9B7BFF" : "rgba(156,163,184,0.16)",
                        }}
                      />
                    </div>
                  );
                })}
              </div>
              <div className="mt-2 flex justify-between text-[10px] text-[#9CA3B8]">
                <span>{data.activity[0]?.date}</span>
                <span>{data.activity[data.activity.length - 1]?.date}</span>
              </div>
            </div>

            <div className="ns-surface p-5">
              <div className="mb-4 flex items-center justify-between">
                <h2 className="text-sm font-semibold text-[#F4F5FA]">Knowledge Areas</h2>
                <Link href="/insights" className="text-xs text-[#55D6E8] hover:underline">
                  Full Insights
                </Link>
              </div>
              {data.insights.knowledge_areas.length === 0 ? (
                <p className="text-xs text-[#9CA3B8]">Save memories to populate knowledge areas.</p>
              ) : (
                <div className="space-y-2.5">
                  {data.insights.knowledge_areas.map((area) => {
                    const ratio = Math.max(
                      8,
                      Math.round((area.memories / Math.max(1, data.stats.total_memories)) * 100)
                    );
                    return (
                      <div key={area.category}>
                        <div className="mb-1 flex justify-between text-xs">
                          <span className="text-[#F4F5FA]">{area.category}</span>
                          <span className="text-[#9CA3B8]">{area.memories}</span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#151C2C]">
                          <div
                            className="h-full rounded-full bg-[#55D6E8]"
                            style={{ width: `${ratio}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </section>

          {/* Recently Saved Memories + Timeline & Insights Highlights */}
          <section className="grid gap-4 lg:grid-cols-2">
            <div className="ns-surface p-5">
              <div className="mb-4 flex items-center justify-between">
                <h2 className="text-sm font-semibold text-[#F4F5FA]">Recently Saved Memories</h2>
                <Link href="/library" className="text-xs text-[#55D6E8] hover:underline">
                  View Library
                </Link>
              </div>
              {data.recent_memories.length === 0 ? (
                <p className="text-xs text-[#9CA3B8]">No memories saved yet.</p>
              ) : (
                <div className="space-y-2.5">
                  {data.recent_memories.map((mem) => (
                    <button
                      key={mem.id}
                      type="button"
                      onClick={() => openMemoryModal(mem.id)}
                      className="ns-elevated flex w-full items-start justify-between gap-3 p-3.5 text-left transition-colors hover:border-[rgba(243,185,105,0.45)]"
                    >
                      <div className="min-w-0">
                        <p className="truncate text-sm font-medium text-[#F4F5FA]">{mem.title}</p>
                        <p className="mt-0.5 line-clamp-2 text-xs text-[#9CA3B8]">
                          {mem.summary || mem.original_content}
                        </p>
                      </div>
                      <ToneBadge tone="amber">{mem.category}</ToneBadge>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="space-y-4">
              <div className="ns-surface p-5">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-[#F4F5FA]">Timeline Highlights</h2>
                  <Link href="/timeline" className="text-xs text-[#55D6E8] hover:underline">
                    Open Timeline
                  </Link>
                </div>
                {data.insights.timeline_stats.recent_events.length === 0 ? (
                  <p className="text-xs text-[#9CA3B8]">
                    No historical timeline events extracted yet.
                  </p>
                ) : (
                  <div className="space-y-2.5">
                    {data.insights.timeline_stats.recent_events.slice(0, 4).map((item) => (
                      <div key={item.event.id} className="ns-elevated p-3 text-xs">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-medium text-[#F4F5FA]">
                            {item.event.event_title}
                          </span>
                          <ToneBadge tone="violet">{item.event.event_date_display}</ToneBadge>
                        </div>
                        <p className="mt-1 text-[#9CA3B8]">
                          Memory: {item.memory_title} • Saved {item.saved_date_display}
                        </p>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="ns-surface p-5">
                <div className="mb-3 flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-[#9B7BFF]" />
                  <h2 className="text-sm font-semibold text-[#F4F5FA]">Personal Insights</h2>
                </div>
                <div className="grid gap-3 text-xs sm:grid-cols-2">
                  <div>
                    <p className="font-medium text-[#9CA3B8]">Top Technologies</p>
                    <p className="mt-1 text-[#F4F5FA]">
                      {data.insights.top_technologies.length > 0
                        ? data.insights.top_technologies
                            .slice(0, 4)
                            .map((t) => `${t.name} (${t.mentions})`)
                            .join(", ")
                        : "None extracted yet"}
                    </p>
                  </div>
                  <div>
                    <p className="font-medium text-[#9CA3B8]">Active Projects</p>
                    <p className="mt-1 text-[#F4F5FA]">
                      {data.insights.active_projects.length > 0
                        ? data.insights.active_projects
                            .slice(0, 4)
                            .map((p) => `${p.name} (${p.mentions})`)
                            .join(", ")
                        : "None extracted yet"}
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
